"""Fixed held-out text cohorts and auditable content-only quality metrics."""
from __future__ import annotations

import math

import numpy as np
import torch

from .lattice import PackedLattice
from .memmap_corpus import MemmapLatticeCorpus


def make_cohorts(directory, specials, *, test=200, calibration=64, rows=6, cols=66, seed=20261111):
    corpus = MemmapLatticeCorpus(directory, rows=rows, specials=specials, document_range=(.98,1.))
    total = len(corpus.doc_lines)
    rng = np.random.default_rng(seed)
    output = {}
    for label,lo,hi,count in [("calibration",.98,.985,calibration),("test",.985,1.,test)]:
        eligible = np.arange(int(total*lo),int(total*hi))
        eligible = eligible[corpus.doc_lines[eligible]>=rows]
        chosen = rng.choice(eligible,size=count,replace=False)
        items=[]
        for doc in chosen:
            offset=int(rng.integers(0,int(corpus.doc_lines[doc])-rows+1))
            start=int(corpus.doc_offsets[doc])+offset
            tokens=[list(corpus._line(start+r)) for r in range(rows)]
            if any(len(row)>cols-2 for row in tokens):raise ValueError("reference exceeds fixed capacity")
            if any(t in (specials.bos,specials.sot,specials.eol,specials.void) for row in tokens for t in row):
                raise ValueError("reserved token inside corpus content")
            items.append({"item_id":f"text/{int(doc)}/{offset}","document_id":int(doc),"line_offset":offset,"rows":tokens,
                          "seed":tokens[0][:12]})
        output[label]=items
    assert not ({i['document_id'] for i in output['calibration']} & {i['document_id'] for i in output['test']})
    return output


def pack_item(item,specials,*,rows=6,cols=66):
    targets=torch.full((rows,cols),specials.void,dtype=torch.long)
    content=torch.zeros((rows,cols),dtype=torch.bool)
    for r,tokens in enumerate(item['rows']):
        targets[r,0]=specials.bos if r==0 else specials.sot
        targets[r,1:len(tokens)+1]=torch.tensor(tokens,dtype=torch.long)
        targets[r,len(tokens)+1]=specials.eol
        content[r,1:len(tokens)+1]=True
    return PackedLattice(targets,content,specials.bos,specials.sot,specials.eol,specials.void)


def content_bytes(rows,seed,byte_lengths):
    return sum(byte_lengths[t] for r,row in enumerate(rows) for t in (row[len(seed):] if r==0 else row))


def generation_counts(rows,seed):
    continuation=[row[len(seed):] if r==0 else row for r,row in enumerate(rows)]
    grams=[tuple(row[i:i+3]) for row in continuation for i in range(max(0,len(row)-2))]
    return {"trigrams":len(grams),"unique_trigrams":len(set(grams)),
            "distinct3":len(set(grams))/max(1,len(grams))}


def judge_sequence(row,seed,specials):
    tokens=[specials.bos,specials.sot];flags=[False,False]
    for r,line in enumerate(row):
        tokens.extend(line);flags.extend([False]*len(seed)+[True]*(len(line)-len(seed)) if r==0 else [True]*len(line))
        tokens.append(specials.eol);flags.append(False)
    return tokens,flags


def aggregate(records,*,resamples=2000,seed=0):
    names=sorted({r['policy'] for r in records})
    ids=sorted({r['item_id'] for r in records})
    indexed={(r['item_id'],r['policy']):r for r in records}
    assert len(indexed)==len(records)==len(ids)*len(names)
    result={}
    for name in names:
        rows=[indexed[i,name] for i in ids]
        def metrics(chosen):
            subset=[rows[i] for i in chosen]
            base=[indexed[ids[i],'ar'] for i in chosen]
            nll=sum(r['teacher_nll'] for r in subset);nbytes=sum(r['teacher_bytes'] for r in subset)
            bpb=nll/(math.log(2)*nbytes)
            base_bpb=sum(r['teacher_nll'] for r in base)/(math.log(2)*sum(r['teacher_bytes'] for r in base))
            time=sum(r['request_ms'] for r in subset);tokens=sum(r['content_tokens'] for r in subset)
            base_time=sum(r['request_ms'] for r in base);base_tokens=sum(r['content_tokens'] for r in base)
            per_token=time/max(tokens,1)
            return bpb,100*(bpb/base_bpb-1),(base_time/max(base_tokens,1))/per_token,per_token
        actual=metrics(range(len(rows)))
        rng=np.random.default_rng(seed)
        draws=np.array([metrics(rng.integers(len(rows),size=len(rows))) for _ in range(resamples)])
        ci=np.percentile(draws,[2.5,97.5],axis=0)
        result[name]={"problems":len(rows),"bpb":actual[0],"bpb_ci95":ci[:,0].tolist(),
            "relative_bpb_gap_percent":actual[1],"relative_bpb_gap_ci95_percent":ci[:,1].tolist(),
            "content_throughput_speedup_vs_ar":actual[2],"speedup_ci95":ci[:,2].tolist(),
            "ms_per_content_token":actual[3],"ms_per_content_token_ci95":ci[:,3].tolist(),
            "mean_request_ms":float(np.mean([r['request_ms'] for r in rows])),
            "mean_content_tokens":float(np.mean([r['content_tokens'] for r in rows])),
            "mean_rounds":float(np.mean([r['rounds'] for r in rows])),
            "content_tokens_per_round":sum(r['content_tokens'] for r in rows)/sum(r['rounds'] for r in rows),
            "mean_distinct3":float(np.mean([r['distinct3'] for r in rows])),
            "rows_terminated_fraction":sum(sum(r['ended']) for r in rows)/(6*len(rows)),
            "requests_with_capped_rows_fraction":sum(r['capped_rows']>0 for r in rows)/len(rows)}
        if all('judge_nll' in r for r in rows):
            result[name]['judge_bpb']=sum(r['judge_nll'] for r in rows)/(math.log(2)*sum(r['judge_bytes'] for r in rows))
    return result
