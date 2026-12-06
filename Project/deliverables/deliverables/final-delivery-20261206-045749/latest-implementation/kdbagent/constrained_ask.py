"""Opt-in local constrained retrieval backend."""
import json, re, sys
from typing import Literal
from pydantic import Field, create_model
from pydantic_ai import Agent, NativeOutput, ModelRetry
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits
from kdb_tools.tools import KdbTools
from .ask import Answer, Claim

def constrained_answer(ctx, question):
    tools=KdbTools(ctx.root,ctx=ctx)
    model=OpenAIChatModel('qwen2.5:3b',provider=OpenAIProvider(base_url='http://127.0.0.1:11434/v1',api_key='ollama'),profile={'supports_json_schema_output':True})
    settings={'temperature':0,'max_tokens':256,'timeout':150}
    # Fixed read-only table names; no model-generated SQL.
    inventory=[]
    for table in ('results','models','papers','datasets','trained_on','contested','analyses'):
        cursor=ctx.lake.con.execute('SELECT * FROM main.'+table)
        names=[d[0] for d in cursor.description]
        for values in cursor.fetchall():
            row=dict(zip(names,values)); inventory.append((table,row))
    print('SEARCH INVENTORY:',len(inventory),flush=True, file=sys.stderr)
    def tokens(s): return set(re.findall(r'[a-z0-9]+',s.lower()))-{'the','a','an','of','in','did','what','was','is','report','reported','its','original','paper','table'}
    def run(question):
        seen={}
        keywords=question
        terms=tokens(keywords)
        if not terms: return Answer(answerable=False,note="No search terms")
        ranked=[]
        for table,row in inventory:
            fields=' '.join(str(row.get(k) or '') for k in ('iri','title','model','benchmark','suite','metric','perturbation','claim','description'))
            score=len(terms & tokens(fields)) + 2*len(terms & tokens(str(row.get("title") or "")))
            if score and table == "results":
                identity=str(row.get("iri") or "").lower()
                title=str(row.get("title") or "").lower()
                if terms.intersection({"average","overall","aggregate","mean"}):
                    aggregate=any(word in tokens(identity+" "+title) for word in ("average","overall","aggregate","mean"))
                    score += 30 if aggregate else -30
                if "libero" in terms and "plus" not in terms and "libero-plus" in identity:
                    score -= 20
            if score > 0: ranked.append((score,str(row["iri"]),row))
        ranked.sort(key=lambda x:(-x[0],x[1]))
        out=[]
        for _,iri,_ in ranked[:3]:
            row=tools.get_object(iri)
            if not row or not row.get('evidence'): continue
            key='R'+str(len(seen)) if iri not in [r['iri'] for r in seen.values()] else next(k for k,r in seen.items() if r['iri']==iri)
            seen[key]=row
            out.append({'id':key,'title':row.get('title'),'value':row.get('value'),'metric':row.get('metric')})
        print('SEARCH:',keywords,'ROWS:',len(out),flush=True, file=sys.stderr)
        if not seen: return Answer(answerable=False,note="No matching evidence")
        # Short citation IDs bind each allowed reference to its actual row and index.
        refs={}; compact=[]
        for key,row in seen.items():
            ev=[]
            for i,e in enumerate(row['evidence']):
                tag=f'{key}E{i}'; refs[tag]=(row['iri'],i)
                ev.append({'id':tag,'text':e.get('value') or e.get('quote') or '', 'page':e.get('page')})
            compact.append({'id':key,'title':row.get('title'),'value':row.get('value'),'metric':row.get('metric'),'evidence':ev})
        Citation=Literal[tuple(refs)]
        C=create_model('ConstrainedClaim',text=(str,...),citations=(list[Citation],Field(min_length=1)))
        A=create_model('ConstrainedAnswer',answerable=(bool,...),claims=(list[C],...),note=(str,...))
        generator=Agent(model,output_type=NativeOutput(A,strict=False),instructions='Answer only from the supplied rows. Cite relevant evidence IDs, including numerical value evidence for numerical claims. If insufficient, answerable=false and claims empty. Otherwise use factual claims and empty note.',model_settings=settings,retries=1)
        @generator.output_validator
        def validate(a):
            if a.answerable != bool(a.claims): raise ModelRetry('answerable must match whether claims exist')
            for c in a.claims:
                if not c.text.strip() or len({refs[t][0] for t in c.citations})!=1: raise ModelRetry('Each nonempty claim must cite one row only')
            return a
        a=generator.run_sync(question+'\nRows: '+json.dumps(compact,default=str),usage_limits=UsageLimits(request_limit=3)).output
        claims=[]
        for c in a.claims:
            iri=refs[c.citations[0]][0]; indexes=sorted({refs[t][1] for t in c.citations}); row=tools.get_object(iri)
            assert row and all(0<=i<len(row['evidence']) for i in indexes)
            claims.append(Claim(text=c.text,object=iri,evidence=indexes))
        return Answer(answerable=a.answerable,claims=claims,note=a.note)
    return run(question)
