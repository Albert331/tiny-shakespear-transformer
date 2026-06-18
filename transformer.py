import torch
import torch.nn as nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_internval = 300
eval_iters = 200


with open('./tiny.txt', 'r', encoding='utf-8') as f:
  text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)


stoi = { ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[s] for s in l)

data = torch.tensor(encode(text),dtype = torch.long)


n = int(len(data)*0.9)
train_data = data[:n]
test_data= data[n:]


torch.manual_seed(1337)
block_size = 8
batch_size =32

def get_batch(split):
  data = train_data if split== 'train' else test_data
  ix = torch.randint(len(data)-block_size,(batch_size,))
  x = torch.stack([data[i:block_size+i] for i in ix])
  y = torch.stack([data[1+i:i+block_size+1] for i in ix])
  x,y = x.to(device),y.to(device)
  return x,y

@torch.no_grad()
def estimate_loss():
  out={  }
  m.eval()
  for split in ['train','val']:
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
       x,y = get_batch(split)
       logits,loss = m(x,y)
       losses[k] = loss.item()
    out[split] = losses.mean()
  m.train()
  return out





class BigramLanguageModel(nn.Module):
  def __init__(self,vocab_size):
      super().__init__()
      self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)


  def forward(self, idx, targets=None):
      logits = self.token_embedding_table(idx)

      if targets is None:
        return logits, None

      b, t, c = logits.shape
      logits = logits.view(b*t,c)
      targets = targets.view(b*t)
      loss = F.cross_entropy(logits, targets)
      return logits, loss



  def generate(self,idx, max_new_tokens):
      for _ in range(max_new_tokens):
        logits, loss = self(idx)
        logits = logits[:,-1,:]
        prob = F.softmax(logits,dim=1)
        idx_next = torch.multinomial(prob,num_samples=1)
        idx = torch.cat((idx,idx_next),dim=1)
      return idx


m = BigramLanguageModel(vocab_size)
m = m.to(device)



optimizer = torch.optim.AdamW(m.parameters(),lr=1e-3)



for steps in range(10000):
  if steps % eval_internval == 0:
    losses = estimate_loss()
    print(f'step {steps}: estimate train loss {losses['train']:.4f}') 

  xt,yt = get_batch('train')

  logits,loss = m(xt,yt)
  optimizer.zero_grad(set_to_none=True)
  loss.backward()
  optimizer.step()


print(decode(m.generate(idx = torch.zeros((1,1),dtype=torch.long,device=device),max_new_tokens=300)[0].tolist()))