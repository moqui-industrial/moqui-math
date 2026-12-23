"""Numerical audit of the XML operands against a separate NumPy forward pass."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json, math
import numpy as np
from scipy.special import erf, softmax
from expand import root, expand

def inputs(bert):
    rng=np.random.default_rng(413)
    def w(*shape): return rng.normal(0,.15,shape)
    p=dict(ids=np.array([[1,5,2,7]]),pos=np.arange(4)[None],E=w(13,8),W=w(8,8),
           M=np.zeros((4,4)) if bert else np.triu(np.full((4,4),-10000.),1))
    if bert: p.update(seg=np.array([[0,0,1,1]]),J=w(2,8))
    for k in ['init' if bert else 'last','n1','n2','m1','m2']:
        p[k+'g']=1+w(8); p[k+'b']=w(8)
    for i in '12':
        for c in 'qkvo':
            p['a'+i+'W'+c]=w(8,8); p['a'+i+'b'+c]=w(8)
        for k,shape in zip('UcVd',[(8,16),(16,),(16,8),(8,)]): p['f'+i+k]=w(*shape)
    return p

def op(t,x,*args):
    if t=='TtEmbedding': return x[args[0]]
    if t=='TtTensorAdd': return x+args[0]
    if t=='TtAffine': return x@args[0]+args[1]
    if t=='TtMatrixProduct': return x@args[0]
    if t=='TtMatrixTranspose': return x.T
    if t=='TtLayerNorm':
        g,b,e=args
        return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+e)*g+b
    if t=='TtTensorGelu':
        return .5*x*(1+(np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)) if args[0] else erf(x/np.sqrt(2))))
    if t=='TtMultiHeadAttention':
        wo,bo,m,h=args[6:]; h=int(h)
        q,k,v=[(x@args[i].T+args[i+1]).reshape(*x.shape[:2],h,-1).swapaxes(1,2) for i in (0,2,4)]
        a=softmax(q@k.swapaxes(-1,-2)/np.sqrt(k.shape[-1])+m,axis=-1)
        return (a@v).swapaxes(1,2).reshape(x.shape)@wo.T+bo
    raise ValueError(t)

def xmlrun(name,p):
    doc=ET.parse(root/'seed'/(name+'.xml')).getroot()
    assert len(doc.findall('moqui.math.MathModel'))==1
    ops={e.get('transformationId'):e.get('transformationTypeEnumId') for e in doc.findall('moqui.math.Transformation')}
    edges={k:{} for k in ops}
    vals={name+'_'+k:v for k,v in p.items()}
    for e in doc.findall('moqui.math.Parameter'):
        vals[e.get('parameterId')]=float(e.get('numericValue'))
    for e in doc.findall('moqui.math.TransformationOperand'):
        src,=[v for k,v in e.attrib.items() if k.startswith('operand') and k.endswith('Id') and k!='operandTypeEnumId']
        edges[e.get('transformationId')][int(e.get('operandIndex'))]=src
    if name=='TinyGpt':
        assert edges[name+'_logits_Op_1'][0]==edges[name+'_tokY_Op_0'][0]==name+'_E'
    def get(k):
        if k not in vals:
            vals[k]=op(ops[k],*(get(edges[k][i]) for i in range(len(edges[k]))))
        return vals[k]
    get(name+('_m2Y' if name=='TinyBert' else '_logits'))
    assert ops.keys()<=vals.keys()
    return {k[len(name)+1:]:vals[k] for k in ops}

def reference(p,bert):
    # Explicit heads, with packed QKV, on one sequence.
    out={}
    def emit(k,x):
        out[k]=x[None]
        return x
    def ln(k,x):
        z=x-np.mean(x,axis=1)[:,None]
        return emit(k+'Y',p[k+'g']*z/np.sqrt((z*z).sum(1)[:,None]/8+(1e-12 if bert else 1e-5))+p[k+'b'])
    x=emit('tokY',p['E'][p['ids'][0]]+p['W'][:4])
    if bert: x=ln('init',emit('emb',x+p['J'][p['seg'][0]]))
    for i in '12':
        a='a'+i; f='f'+i
        u=x if bert else ln('n'+i,x)
        q,k,v=np.split(u@np.vstack([p[a+'W'+s] for s in 'qkv']).T+np.hstack([p[a+'b'+s] for s in 'qkv']),3,axis=1)
        heads=[]
        for j in (0,4):
            sl=slice(j,j+4)
            weights=np.exp(q[:,sl]@k[:,sl].T*.5)
            if not bert: weights=np.tril(weights)
            heads.append((weights/weights.sum(1)[:,None])@v[:,sl])
        x=emit('r'+i,x+emit(a+'Y',np.hstack(heads)@p[a+'Wo'].T+p[a+'bo']))
        if bert: x=ln('n'+i,x)
        y=(x if bert else ln('m'+i,x))@p[f+'U']+p[f+'c']
        act=np.vectorize(lambda t:t*(1+(math.erf(t/math.sqrt(2)) if bert else math.tanh(.7978845608028654*(t+.044715*t**3))))/2)
        x=emit('s'+i,x+emit(f+'Y',act(y)@p[f+'V']+p[f+'d']))
        if bert: x=ln('m'+i,x)
    if not bert: emit('logits',ln('last',x)@p['E'].T)
    return out

if __name__=='__main__':
    for name in ['TinyBert','TinyGpt']:
        path=root/'expanded'/(name+'.math')
        before=path.read_bytes()
        expand(root/'models'/path.name)
        assert before==path.read_bytes()
        bert=name=='TinyBert'; p=inputs(bert); key='m2Y' if bert else 'logits'
        ref=reference(p,bert); got=xmlrun(name,p)
        for k,x in ref.items(): np.testing.assert_allclose(got[k],x,rtol=0,atol=1e-10)
        print(name,len(got),'nodes',len(ref),'checks, max absolute error',max(abs(got[k]-x).max() for k,x in ref.items()))
        alt=dict(p,ids=np.array([[1,5,2,9]]))
        delta=abs(xmlrun(name,alt)[key]-got[key])
        print('prefix delta',delta[:,:3].max(),'last delta',delta[:,3].max())
        assert delta[:,3].max()>1e-6
        if bert:
            assert delta[:,:3].max()>1e-6
            mask=p['M'].copy(); mask[:,3]=-10000.
            np.testing.assert_allclose(xmlrun(name,dict(alt,M=mask))[key][:,:3],xmlrun(name,dict(p,M=mask))[key][:,:3],rtol=0,atol=1e-12)
        else: assert delta[:,:3].max()<1e-12
        bad=dict(p); bad['a2Wq']=p['a1Wq']
        assert abs(xmlrun(name,bad)[key]-ref[key]).max()>1e-7
        file=root/'fixtures'/(name+'.json')
        data=dict(inputs=p,expected=ref)
        file.write_text(json.dumps(data,default=lambda a:a.tolist(),indent=1))
        print('PASS')
