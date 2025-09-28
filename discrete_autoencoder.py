import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerDecoder, TransformerDecoderLayer
from transformers import BertTokenizer, BertModel

class DiscreteAutoencoder(nn.Module):

    hidden_size = 768 # For BERT
    num_bits = 16
    filter_size = 4096
    vocab_size = 32000

    nhead = 12
    num_decoder_layers = 6
    
    def __init__(self, K): 
        super().__init__()
        self.K = K

        # BERT word embedding
        self.bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.bert_model = BertModel.from_pretrained('bert-base-uncased')
        # Optional to freeze params
        for param in self.bert_model.parameters():
            param.requires_grad = False

        # Compression
        self.dense_compress = nn.Linear(self.hidden_size, self.num_bits)

        # Conv layers for input halving
        self.conv_1d_1 = nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=3, stride=1, padding=1)
        self.conv_1d_2 = nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=3, stride=1, padding=1)
        self.conv_1d_3 = nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=3, stride=1, padding=1)
        self.layer_norm = nn.BatchNorm1d(self.hidden_size) 
        self.down_conv = nn.Conv1d(self.hidden_size, self.hidden_size, kernel_size=2, stride=2, padding=0)

        # Fully connected layers for discrete to cts convert
        self.fc_1a = nn.Linear(self.num_bits, self.filter_size)
        self.fc_1b = nn.Linear(self.num_bits, self.filter_size)
        self.fc_2 = nn.Linear(self.filter_size, self.filter_size)
        self.fc_res = nn.Linear(self.filter_size, self.hidden_size)

        # Transformer
        decoder_layer = TransformerDecoderLayer(d_model=self.hidden_size, nhead=self.nhead, dim_feedforward=self.filter_size, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layer, num_layers=self.num_decoder_layers)

        # For training (output layer & '#' embedding)
        self.fc_out = nn.Linear(self.hidden_size, self.vocab_size)
        self.sep_emb = nn.Parameter(torch.randn(1, 1, self.hidden_size))

    # ---------- Halving the input s ----------

    def _single_step(self, x):
        residual = x
        
        # Three times: 1-d conv - norm - relu
        out = self.conv_1d_1(x)
        out = self.layer_norm(out)
        out = F.relu(out)

        out = self.conv_1d_2(out)
        out = self.layer_norm(out)
        out = F.relu(out)

        out = self.conv_1d_3(out)
        out = self.layer_norm(out)
        out = F.relu(out)

        # Forming residual block.
        # TODO: note 'doubao' asks me to put relu after the residual
        out += residual

        # Halving the size.
        out = self.down_conv(out)

        return out
    
    def _k_step_downsample(self, x):
        out = x
        for _ in range(self.K):
            out = self._single_step(out)
        return out

    # ---------- Discrete Autoencoder ----------

    def _saturating_sigmoid(self, x):
        sigmoid = torch.sigmoid(x)
        return torch.clamp(1.2 * sigmoid - 0.1, min=0.0, max=1.0)
    
    def _semantic_hashing(self, x):
        v = self.dense_compress(x) 
        
        # Train: add noise, with N(0, 1)
        if self.training:
            noise = torch.normal(0.0, 1.0, size=v.shape, device=v.device)
            v_n = v + noise
        else:
            v_n = v
        
        v1 = self._saturating_sigmoid(v_n) 
        v2 = (v_n < 0).float()
        
        # Train: v1 or v2; Test: v2
        if self.training:
            use_v1 = torch.rand(v.shape[0], 1, 1, device=v.device) < 0.5
            out_forward = torch.where(use_v1, v1, v2)
            out = v1 + (out_forward - v1).detach()
        else:
            out = v2
        return out
    
    def _get_c_s(self, s_emb):
        # TODO: is transpose needed?
        s_emb_trans = s_emb.transpose(1, 2) 
        s_prime_trans = self._k_step_downsample(s_emb_trans)
        s_prime = s_prime_trans.transpose(1, 2)
        c_s = self._semantic_hashing(s_prime)
        return c_s

    # ---------- concatnate c(s) with s ----------

    def _discrete_to_continuous(self, vd):
        h1a = self.fc_1a(vd)
        h1b = self.fc_1b(1.0 - vd)
        h2 = self.fc_2(F.relu(h1a + h1b))
        out = self.fc_res(F.relu(h2))  
        return out

    def _concat_c_s_with_s(self, c_s, s_emb):
        c_s_cnt = self._discrete_to_continuous(c_s)
        c_s_cnt_rev = torch.flip(c_s_cnt, dims=[1]) 
        # TODO: or should I use simply "#"
        sep_emb = self.sep_emb.expand(c_s.shape[0], 1, self.hidden_size)
        concat_seq = torch.cat([c_s_cnt_rev, sep_emb, s_emb], dim=1)
        return concat_seq

    # ---------- Training and testing ----------

    def _text_to_vec(self, text, max_len=128):
        inputs = self.bert_tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt"
        ).to(next(self.parameters()).device) 
        
        with torch.no_grad() if not self.training else torch.enable_grad():
            bert_outputs = self.bert_model(** inputs)
        s_emb = bert_outputs.last_hidden_state  
        return s_emb, inputs["input_ids"]

    def forward(self, src_text, tgt_text):
        s_emb, _ = self._text_to_vec(src_text) 
        tgt_emb, tgt_id = self._text_to_vec(tgt_text)

        #  Prepare for x and y
        c_s = self._get_c_s(s_emb) 
        concat_seq = self._concat_c_s_with_s(c_s, s_emb)  
        tgt_emb = tgt_emb[:, :-1, :]  
        tgt_labels = tgt_id[:, 1:]
        
        decoder_out = self.transformer_decoder(tgt=tgt_emb, memory=concat_seq)
        logits = self.fc_out(decoder_out) 
        
        # Calculate H
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size), 
            tgt_labels.reshape(-1)
        )
        return loss, c_s

    def infer_c_s(self, src_text):
        self.eval()
        with torch.no_grad():
            s_emb, _ = self._text_to_vec(src_text)
            c_s = self._get_c_s(s_emb) 
        return c_s, s_emb

    def beam_search_decode(self, src_text, beam_size=5, max_len=50):
        self.eval()
        with torch.no_grad():
            # Prepare for x=c(s)+s
            c_s, s_emb = self.infer_c_s(src_text)
            concat_seq = self._concat_c_s_with_s(c_s, s_emb)
            batch_size = len(src_text)
            device = next(self.parameters()).device

            # Init beam search（<sos>=1，<eos>=2，<pad>=0）
            sos_token = torch.tensor([101], device=device).expand(batch_size, 1)
            beam_scores = torch.zeros(batch_size, beam_size, device=device)
            beam_seqs = sos_token.unsqueeze(1).repeat(1, beam_size, 1) 

            # Predicting
            for _ in range(max_len - 1):
                beam_texts = []
                for b in range(batch_size):
                    for k in range(beam_size):
                        # token ID to text
                        seq_ids = beam_seqs[b, k].cpu().numpy().tolist()
                        text = self.bert_tokenizer.decode(seq_ids, skip_special_tokens=False)
                        beam_texts.append(text)
                
                beam_emb, _ = self._text_to_vec(beam_texts, max_len=beam_seqs.shape[-1] + 1)
                decoder_out = self.transformer_decoder(
                    tgt=beam_emb, 
                    memory=concat_seq.repeat_interleave(beam_size, dim=0)
                )
                log_probs = F.log_softmax(self.fc_out(decoder_out[:, -1, :]), dim=-1)
                log_probs = log_probs.reshape(batch_size, beam_size, -1)

                # Update beam scores and list
                total_scores = beam_scores.unsqueeze(-1) + log_probs
                total_scores = total_scores.reshape(batch_size, -1)  
                top_scores, top_idx = total_scores.topk(beam_size, dim=-1) 

                beam_seqs_new = []
                for b in range(batch_size):
                    seq_list = []
                    for k in range(beam_size):
                        prev_k = top_idx[b, k] // self.vocab_size 
                        token = top_idx[b, k] % self.vocab_size  
                        seq = torch.cat([beam_seqs[b, prev_k], token.unsqueeze(0)], dim=0)
                        seq_list.append(seq)
                    beam_seqs_new.append(torch.stack(seq_list, dim=0))
                beam_seqs = torch.stack(beam_seqs_new, dim=0)  
                beam_scores = top_scores

                # End cond
                eos_mask = (beam_seqs == 102).any(dim=-1)
                if eos_mask.all():
                    break

            best_seqs = []
            for b in range(batch_size):
                best_seq_ids = beam_seqs[b, beam_scores[b].argmax()].cpu().numpy()
                # Nothing after <seq>
                eos_pos = (best_seq_ids == 102).nonzero()[0]
                if len(eos_pos) > 0:
                    best_seq_ids = best_seq_ids[:eos_pos[0] + 1]
                best_text = self.bert_tokenizer.decode(best_seq_ids, skip_special_tokens=True)
                best_seqs.append(best_text)
            return best_seqs, c_s