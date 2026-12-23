"""Optional cross-check. Requires torch and transformers==4.57.1. No downloads."""
import json
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import BertModel,BertConfig,GPT2LMHeadModel,GPT2Config

def copy(dst,x):
    assert tuple(dst.shape)==x.shape
    dst.copy_(torch.from_numpy(x))

@torch.no_grad()
def run(bert):
    name='TinyBert' if bert else 'TinyGpt'
    data=json.loads((Path(__file__).parent/'fixtures'/(name+'.json')).read_text())
    p={k:np.asarray(v) for k,v in data['inputs'].items()}
    def norm(layer,k):
        copy(layer.weight,p[k+'g'])
        copy(layer.bias,p[k+'b'])
    def proj(layer,w,b):
        copy(layer.weight,w)
        copy(layer.bias,b)
    ids=torch.from_numpy(p['ids']).long()
    pos=torch.from_numpy(p['pos']).long()
    if bert:
        cfg=BertConfig(vocab_size=13,hidden_size=8,num_attention_heads=2,num_hidden_layers=2,
                       intermediate_size=16,max_position_embeddings=8,type_vocab_size=2,
                       layer_norm_eps=1e-12,hidden_act='gelu')
        cfg._attn_implementation='eager'
        model=BertModel(cfg,add_pooling_layer=False).double().eval()
        emb=model.embeddings
        copy(emb.word_embeddings.weight,p['E'])
        copy(emb.position_embeddings.weight,p['W'])
        copy(emb.token_type_embeddings.weight,p['J'])
        norm(emb.LayerNorm,'init')
        for i,l in enumerate(model.encoder.layer,1):
            a,f='a'+str(i),'f'+str(i)
            for s,linear in zip('qkv',[l.attention.self.query,l.attention.self.key,l.attention.self.value]):
                proj(linear,p[a+'W'+s],p[a+'b'+s])
            proj(l.attention.output.dense,p[a+'Wo'],p[a+'bo'])
            norm(l.attention.output.LayerNorm,'n'+str(i))
            proj(l.intermediate.dense,p[f+'U'].T,p[f+'c'])
            proj(l.output.dense,p[f+'V'].T,p[f+'d'])
            norm(l.output.LayerNorm,'m'+str(i))
        out=model(input_ids=ids,position_ids=pos,attention_mask=torch.ones_like(ids),
                  token_type_ids=torch.from_numpy(p['seg']).long()).last_hidden_state
        key='m2Y'
    else:
        cfg=GPT2Config(vocab_size=13,n_positions=8,n_embd=8,n_layer=2,n_head=2,n_inner=16,
                       activation_function='gelu_new',layer_norm_epsilon=1e-5,use_cache=False,
                       bos_token_id=0,eos_token_id=12,tie_word_embeddings=True)
        cfg._attn_implementation='eager'
        model=GPT2LMHeadModel(cfg).double().eval()
        t=model.transformer
        model.tie_weights()
        assert t.wte.weight is model.lm_head.weight
        copy(t.wte.weight,p['E'])
        copy(t.wpe.weight,p['W'])
        norm(t.ln_f,'last')
        for i,l in enumerate(t.h,1):
            a,f='a'+str(i),'f'+str(i)
            norm(l.ln_1,'n'+str(i))
            norm(l.ln_2,'m'+str(i))
            proj(l.attn.c_attn,np.hstack([p[a+'W'+s].T for s in 'qkv']),
                 np.concatenate([p[a+'b'+s] for s in 'qkv']))
            proj(l.attn.c_proj,p[a+'Wo'].T,p[a+'bo'])
            proj(l.mlp.c_fc,p[f+'U'],p[f+'c'])
            proj(l.mlp.c_proj,p[f+'V'],p[f+'d'])
        out=model(input_ids=ids,position_ids=pos,use_cache=False).logits
        key='logits'
    expected=np.asarray(data['expected'][key])
    print(name,'max abs',np.max(np.abs(out.numpy()-expected)))
    np.testing.assert_allclose(out.numpy(),expected,rtol=0,atol=1e-6)

if __name__=='__main__':
    print(torch.__version__,transformers.__version__)
    assert transformers.__version__=='4.57.1'
    run(True)
    run(False)
