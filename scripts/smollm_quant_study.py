#!/usr/bin/env python3
"""Which int8 steps lose real SmolLM-135M? A fake-quantization study in numpy (no chip, no golden model).

    python3 scripts/smollm_quant_study.py      (needs weights/ as for scripts/smollm_real.py, and tokenizers)

Starts from the fp32 forward pass (scripts/smollm_real.py's Ref) and rounds tensors to int8 at the places the chip
does, one recipe at a time, then compares the next token and the logit cosine with fp32 on 5 prompts. Per tensor =
one scale for the tensor (p99.9 / 120, as the golden model calibrates; "max" = max / 127); lane = one scale per
channel (max over the prompt's tokens / 127); smooth = SmoothQuant on the down projection's input (h_j / s_j,
W[:, j] s_j, s_j = max|h_j|^a / max|W_j|^(1 - a)); row = the down weights quantized per output row. Every recipe
quantizes weights to int8 and applies the norm gains before quantizing the norm output. Writes
results/smollm_quant_study.md.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smollm_real import Ref
from tokenizers import Tokenizer
W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")
tok = Tokenizer.from_file(W + "/tokenizer.json")
ref = Ref(W + "/model.safetensors", 30)
def q8w(w): s = np.abs(w).max()/127; return np.clip(np.rint(w/s),-127,127)*s
def q8a(x, mode):   # per-tensor int8 activation, scale p999/120 (golden) or max/127
    a = np.abs(x).ravel()
    s = (np.percentile(a, 99.9)/120) if mode=="p999" else a.max()/127
    return np.clip(np.rint(x/s), -128, 127)*s
def run(ids, qw=False, qres=None, qact=None):
    n=len(ids); x=ref.E[ids].astype(np.float32)
    if qw: x = q8w(ref.E)[ids]
    inv=10000.0**(-np.arange(0,64,2,dtype=np.float32)/64); ang=np.arange(n)[:,None]*inv[None,:]
    cos,sin=np.cos(np.concatenate([ang,ang],1)),np.sin(np.concatenate([ang,ang],1))
    rope=lambda t:t*cos[:,None,:]+np.concatenate([-t[...,32:],t[...,:32]],-1)*sin[:,None,:]
    mask=np.triu(np.full((n,n),-np.inf,dtype=np.float32),1)
    A = (lambda t: q8a(t,qact)) if qact else (lambda t:t)
    R = (lambda t: q8a(t,qres)) if qres else (lambda t:t)
    x = R(x)
    stats=[]
    for Wl in ref.L:
        g = (lambda m: q8w(Wl[m]*Wl["g1"][None,:])) if qw else (lambda m: Wl[m]*Wl["g1"][None,:])
        g2 = (lambda m: q8w(Wl[m]*Wl["g2"][None,:])) if qw else (lambda m: Wl[m]*Wl["g2"][None,:])
        p_ = (lambda m: q8w(Wl[m])) if qw else (lambda m: Wl[m])
        h=A(x/np.sqrt(np.mean(x*x,-1,keepdims=True)+1e-5))
        q=rope(A(h@g("q").T).reshape(n,9,64)); k=rope(A(h@g("k").T).reshape(n,3,64)); v=A(h@g("v").T).reshape(n,3,64)
        k,v=np.repeat(k,3,1),np.repeat(v,3,1)
        s=np.einsum("thd,fhd->htf",q,k)/8+mask; s=np.exp(s-s.max(-1,keepdims=True)); pr=s/s.sum(-1,keepdims=True)
        a=A(np.einsum("htf,fhd->thd",pr,v).reshape(n,576))
        x=R(x+a@p_("o").T)
        h=A(x/np.sqrt(np.mean(x*x,-1,keepdims=True)+1e-5))
        gg=A(h@g2("gate").T); uu=A(h@g2("up").T)
        x=R(x+A((gg/(1+np.exp(-gg)))*uu)@p_("down").T)
        ax=np.abs(x[-1]); stats.append((ax.max()/np.median(ax)))
    lg = (x[-1]/np.sqrt(np.mean(x[-1]**2)+1e-5)*ref.gf) @ (q8w(ref.E) if qw else ref.E).T
    return lg, stats
def qa_lane(t):  # per-lane (channel) scale, max over tokens
    s=np.maximum(np.abs(t).max(0),1e-9)/127; return np.clip(np.rint(t/s),-128,127)*s
def qa(t,mode):
    return t if mode is None else (qa_lane(t) if mode=="lane" else q8a(t,mode))
calib_h={}
def run3(ids, gu="lane", hmode="smooth", res=None, alpha=0.5, wq_down_row=False):
    n=len(ids); x=q8w(ref.E)[ids]
    inv=10000.0**(-np.arange(0,64,2,dtype=np.float32)/64); ang=np.arange(n)[:,None]*inv[None,:]
    cos,sin=np.cos(np.concatenate([ang,ang],1)),np.sin(np.concatenate([ang,ang],1))
    rope=lambda t:t*cos[:,None,:]+np.concatenate([-t[...,32:],t[...,:32]],-1)*sin[:,None,:]
    mask=np.triu(np.full((n,n),-np.inf,dtype=np.float32),1)
    A=lambda t: q8a(t,"p999")
    R=lambda t: qa(t,res)
    x=R(x)
    for li,Wl in enumerate(ref.L):
        h=A(x/np.sqrt(np.mean(x*x,-1,keepdims=True)+1e-5)*Wl["g1"])
        q=rope(A(h@q8w(Wl["q"]).T).reshape(n,9,64)); k=rope(A(h@q8w(Wl["k"]).T).reshape(n,3,64)); v=A(h@q8w(Wl["v"]).T).reshape(n,3,64)
        k,v=np.repeat(k,3,1),np.repeat(v,3,1)
        s=np.einsum("thd,fhd->htf",q,k)/8+mask; s=np.exp(s-s.max(-1,keepdims=True)); pr=s/s.sum(-1,keepdims=True)
        a=A(np.einsum("htf,fhd->thd",pr,v).reshape(n,576))
        x=R(x+a@q8w(Wl["o"]).T)
        h=A(x/np.sqrt(np.mean(x*x,-1,keepdims=True)+1e-5)*Wl["g2"])
        gg=qa(h@q8w(Wl["gate"]).T,gu); uu=qa(h@q8w(Wl["up"]).T,gu)
        hh=(gg/(1+np.exp(-gg)))*uu
        Wd=Wl["down"]
        if hmode=="smooth":   # SmoothQuant: h_j / s_j, W[:, j] * s_j, s_j = max|h_j|^a / max|W_j|^(1-a)
            sj=np.maximum(np.abs(hh).max(0),1e-6)**alpha/np.maximum(np.abs(Wd).max(0),1e-6)**(1-alpha)
            hq=q8a(hh/sj,"max"); Wq=Wd*sj[None,:]
            Wq=(np.clip(np.rint(Wq/(np.abs(Wq).max(1,keepdims=True)/127)),-127,127)*(np.abs(Wq).max(1,keepdims=True)/127)) if wq_down_row else q8w(Wq)
            x=R(x+hq@Wq.T)
        else:
            x=R(x+qa(hh,hmode)@q8w(Wd).T)
    return (x[-1]/np.sqrt(np.mean(x[-1]**2)+1e-5)*ref.gf) @ q8w(ref.E).T
prompts=["The capital of France is","The chemical symbol for gold is","def fibonacci(n):","Once upon a time, there was a little","The largest planet in our solar system is"]
bases=[ref.logits(tok.encode(p).ids) for p in prompts]
rows=[]
def rep(name, **kw):
    out=[]; m=0
    for p,b in zip(prompts,bases):
        lg=run3(tok.encode(p).ids, **kw); t=int(np.argmax(lg)); m+= t==int(np.argmax(b))
        c=float(lg@b/np.linalg.norm(lg)/np.linalg.norm(b))
        out.append(f"{tok.decode([t])!r} ({c:.2f})")
    print(f"{name:52s} {m}/5", "  ".join(out)); rows.append((name, m, out))

print("fp32:", [tok.decode([int(np.argmax(b))]) for b in bases])
rep("today's chip: everything per tensor", gu="p999", hmode="p999", res="p999")
rep("gate/up lane, h smooth 0.8 + row, residual per tensor", gu="lane", hmode="smooth", alpha=0.8, wq_down_row=True, res="p999")
rep("gate/up lane, h per tensor, residual fp32", gu="lane", hmode="p999")
rep("gate/up lane, h smooth 0.5, residual fp32", gu="lane", hmode="smooth", alpha=0.5)
rep("gate/up lane, h smooth 0.8 + row, residual fp32", gu="lane", hmode="smooth", alpha=0.8, wq_down_row=True)
rep("gate/up lane, h smooth 0.8 + row, residual lane", gu="lane", hmode="smooth", alpha=0.8, wq_down_row=True, res="lane")
esc=lambda s: s.replace("|","\\|").replace("\n","\\n")
md=["# Int8 recipes for real SmolLM-135M (generated by scripts/smollm_quant_study.py; do not edit)","",
    "Fake quantization in numpy: the fp32 forward pass with int8 rounding where the chip has it. Weights int8 everywhere, "
    "norm gains applied before the norm output is quantized. Cells: next token (logit cosine with fp32).","",
    "fp32 next tokens: " + ", ".join(repr(tok.decode([int(np.argmax(b))])) for b in bases), "",
    "| recipe | matches fp32 | " + " | ".join(esc(p) for p in prompts) + " |", "|---|---:|" + "---|" * len(prompts)]
for name,m,out in rows: md.append(f"| {name} | {m}/5 | " + " | ".join(esc(o) for o in out) + " |")
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"results")
open(os.path.join(R,"smollm_quant_study.md"),"w").write("\n".join(md)+"\n")
