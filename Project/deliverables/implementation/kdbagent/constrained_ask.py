"""Opt-in local constrained retrieval backend."""
import json, re, sys, os, time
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
    model=OpenAIChatModel(os.environ.get('KDB_QA_MODEL', 'qwen2.5:3b-kdb-8192'),provider=OpenAIProvider(base_url=os.environ.get('KDB_QA_BASE_URL','http://127.0.0.1:11434/v1'),api_key='ollama'),profile={'supports_json_schema_output':True})
    settings={'temperature':0,'max_tokens':320,'timeout':240}
    # Fixed read-only table names; no model-generated SQL.
    inventory=[]
    for table in ('results','models','papers','datasets','trained_on','contested','analyses'):
        cursor=ctx.lake.con.execute('SELECT * FROM main.'+table)
        names=[d[0] for d in cursor.description]
        for values in cursor.fetchall():
            row=dict(zip(names,values)); inventory.append((table,row))
    print('SEARCH INVENTORY:',len(inventory),flush=True, file=sys.stderr)
    media_cursor=ctx.lake.con.execute(
        'SELECT sha256,name,annotates FROM kdb.media'
    )
    media={
        str(sha):{
            'name':name,
            'annotates':annotates
        }
        for sha,name,annotates
        in media_cursor.fetchall()
    }

    def original_sha(sha):
        sha=str(sha or '')
        visited=set()
        while sha in media and media[sha]['annotates']:
            if sha in visited:
                return ''
            visited.add(sha)
            sha=str(media[sha]['annotates'])
        return sha if sha in media else ''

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
        selected=[]
        documents=set()
        candidates=[]

        for score,iri,raw in ranked:
            row=tools.get_object(iri)

            if not row or not row.get('evidence'):
                continue

            usable=[
                e for e in row['evidence']
                if str(e.get('value') or e.get('quote') or '')
                and len(str(e.get('value') or e.get('quote') or ''))<=900
                and original_sha(e.get('sha256'))
            ]

            if not usable:
                continue

            sources={
                original_sha(e.get('sha256'))
                for e in usable
            }

            source_terms=set()

            for e in usable:
                source_terms.update(tokens(str(
                    e.get('quote') or e.get('value') or ''
                )))

            adjusted=score+len(terms & source_terms)

            if row.get('value') is not None and row.get('metric'):
                adjusted+=3

            candidates.append((adjusted,iri,row,sources))

        candidates.sort(key=lambda x:(-x[0],x[1]))

        for candidate in candidates:
            if candidate[3]-documents:
                selected.append(candidate)
                documents.update(candidate[3])

            if len(selected)>=4:
                break

        for candidate in candidates:
            if len(selected)>=4:
                break

            if candidate not in selected:
                selected.append(candidate)

        for _,iri,row,sources in selected:
            key='R'+str(len(seen))
            seen[key]=row

            out.append({
                'id':key,
                'title':row.get('title'),
                'value':row.get('value'),
                'metric':row.get('metric')
            })

        print(
            '[QA] Distinct retrieved documents:',
            len(documents),
            file=sys.stderr,
            flush=True
        )
        print('SEARCH:',keywords,'ROWS:',len(out),flush=True, file=sys.stderr)
        if not seen: return Answer(answerable=False,note="No matching evidence")
        # Short citation IDs bind each allowed reference to its actual row and index.
        refs={}; compact=[]
        for key,row in seen.items():
            ev=[]
            ordered=list(enumerate(row['evidence']))

            def evidence_score(item):
                _,e=item
                text=str(e.get('value') or e.get('quote') or '')
                score=len(terms & tokens(text))
                value=row.get('value')

                if value is not None:
                    try:
                        numbers=re.findall(
                            r'[-+]?\\d+(?:\\.\\d+)?',
                            text
                        )
                        if any(
                            float(n)==float(value)
                            for n in numbers
                        ):
                            score+=5
                    except (TypeError,ValueError):
                        pass

                return score

            ordered.sort(
                key=lambda item:-evidence_score(item)
            )

            for i,e in ordered:
                evidence_text=str(e.get('value') or e.get('quote') or '')
                sha=original_sha(e.get('sha256'))

                if not sha or not evidence_text or len(evidence_text)>900:
                    continue
                if len(ev)>=4:
                    break
                tag=len(refs)+1; refs[tag]=(row['iri'],i)
                ev.append({
                    'id':tag,
                    'text':evidence_text,
                    'page':e.get('page'),
                    'paper':media[sha]['name']
                })
            if ev:
                compact.append({
                    'id':key,
                    'title':row.get('title'),
                    'value':row.get('value'),
                    'metric':row.get('metric'),
                    'conditions':{
                        k:row.get(k)
                        for k in (
                            'model','benchmark','suite','task',
                            'embodiment','perturbation',
                            'trials','trials_reported'
                        )
                        if row.get(k) is not None
                    },
                    'evidence':ev
                })
        if not refs:
            return Answer(answerable=False,claims=[],
                          note="No usable evidence within retrieval budget")
        def normalized(text):
            return ' '.join(
                re.findall(r'[a-z0-9]+',str(text).lower())
            )

        qnorm=normalized(question)
        requested=set()

        # Explicit identifiers are resolved directly against
        # registered original media.
        identifiers=set(re.findall(
            r'(?<![0-9])\\d{4}\\.\\d{4,5}(?![0-9])',
            question
        ))

        for sha,record in media.items():
            name=str(record.get('name') or '')

            if name.removesuffix('.pdf') in identifiers:
                requested.add(original_sha(sha))

        # Generic title and acronym matching.
        for table,paper_row in inventory:
            if table!='papers':
                continue

            title=str(paper_row.get('title') or '')
            prefix=title.split(':',1)[0]
            arxiv=str(paper_row.get('arxiv_id') or '')

            words=re.findall(r'[A-Za-z0-9]+',prefix)

            aliases={
                normalized(prefix),
                normalized(title),
                normalized(''.join(w[0] for w in words)),
                normalized(''.join(words))
            }

            aliases.update(
                normalized(word)
                for word in words
                if len(word)>=5
                and any(c.isupper() for c in word[1:])
            )

            explicit=any(
                len(alias)>=4
                and (' '+alias+' ') in (' '+qnorm+' ')
                for alias in aliases
            )

            if explicit:
                for sha,record in media.items():
                    if arxiv and record['name']==arxiv+'.pdf':
                        requested.add(original_sha(sha))

        requested.discard('')

        available={
            original_sha(
                seen_row['evidence'][index].get('sha256')
            )
            for iri,index in refs.values()
            for seen_row in seen.values()
            if seen_row['iri']==iri
        }

        print(
            '[QA] Explicit requested documents:',
            sorted(media[s]['name'] for s in requested),
            file=sys.stderr,flush=True
        )

        if len(requested)>=2 and not requested<=available:
            return Answer(
                answerable=False,claims=[],
                note='Requested document evidence is unavailable'
            )

        required=requested if len(requested)>=2 else set()

        if required:
            from pydantic import BaseModel
            from pydantic_ai.exceptions import AgentRunError

            class DocumentAnswer(BaseModel):
                answerable: bool
                text: str
                citations: list[int]

            combined=[]
            failures=[]

            for document in sorted(required):
                name=media[document]['name']
                document_refs={}
                document_rows=[]

                for item in compact:
                    evidence=[]

                    for e in item['evidence']:
                        tag=e['id']

                        if tag not in refs:
                            continue

                        iri,index=refs[tag]

                        row=next(
                            r for r in seen.values()
                            if r['iri']==iri
                        )

                        sha=original_sha(
                            row['evidence'][index].get('sha256')
                        )

                        if sha==document:
                            evidence.append(e)
                            document_refs[tag]=(iri,index)

                    if evidence:
                        copy=dict(item)
                        copy['evidence']=evidence
                        document_rows.append(copy)

                print(
                    '[QA] Independent document:',
                    name,
                    'evidence IDs:',
                    sorted(document_refs),
                    file=sys.stderr,
                    flush=True
                )

                if not document_refs:
                    failures.append(name)
                    continue

                document_agent=Agent(
                    model,
                    output_type=NativeOutput(
                        DocumentAnswer,strict=False
                    ),
                    instructions=(
                        'Answer the question using only the supplied '
                        'document evidence. Provide one concise '
                        'supported finding. Preserve numerical '
                        'values and experimental conditions. '
                        'Cite integer evidence IDs from one row. '
                        'If evidence is insufficient, return '
                        'answerable=false, empty text and citations.'
                    ),
                    model_settings={
                        'temperature':0,
                        'max_tokens':160,
                        'timeout':240
                    },
                    retries=0
                )

                @document_agent.output_validator
                def validate_document(a):
                    if not a.answerable:
                        if a.text.strip() or a.citations:
                            raise ModelRetry(
                                'Refusal must contain no claims'
                            )
                        return a

                    if not a.text.strip() or not a.citations:
                        raise ModelRetry(
                            'Missing claim or citation'
                        )

                    if any(
                        tag not in document_refs
                        for tag in a.citations
                    ):
                        raise ModelRetry(
                            'Citation outside requested document'
                        )

                    if len({
                        document_refs[tag][0]
                        for tag in a.citations
                    })!=1:
                        raise ModelRetry(
                            'Claim must cite one evidence row'
                        )

                    return a

                document_prompt=(
                    question
                    +'\\nFor this subtask answer only from: '
                    +name
                    +'\\nAllowed evidence IDs: '
                    +json.dumps(sorted(document_refs))
                    +'\\nEvidence rows: '
                    +json.dumps(document_rows,default=str)
                )

                if len(document_prompt)>16000:
                    failures.append(name)
                    continue

                started=time.monotonic()

                try:
                    result=document_agent.run_sync(
                        document_prompt,
                        usage_limits=UsageLimits(
                            request_limit=1
                        )
                    ).output

                except AgentRunError as exc:
                    print(
                        '[QA] Document generation failed:',
                        name,type(exc).__name__,
                        file=sys.stderr,flush=True
                    )
                    failures.append(name)
                    continue

                print(
                    '[QA] Document request completed:',
                    name,
                    round(time.monotonic()-started,2),
                    'seconds',
                    file=sys.stderr,flush=True
                )

                if not result.answerable:
                    failures.append(name)
                    continue

                iri=document_refs[result.citations[0]][0]

                indexes=sorted({
                    document_refs[tag][1]
                    for tag in result.citations
                })

                combined.append(
                    Claim(
                        text=result.text,
                        object=iri,
                        evidence=indexes
                    )
                )

            if failures:
                return Answer(
                    answerable=False,
                    claims=[],
                    note=(
                        'Insufficient validated evidence for: '
                        +', '.join(failures)
                    )
                )

            return Answer(
                answerable=bool(combined),
                claims=combined,
                note=''
            )

        Citation=int
        C=create_model('ConstrainedClaim',text=(str,...),citations=(list[Citation],Field(min_length=1)))
        A=create_model('ConstrainedAnswer',answerable=(bool,...),claims=(list[C],...),note=(str,...))
        generator=Agent(model,output_type=NativeOutput(A,strict=False),instructions='Answer from supplied evidence only. For questions requesting multiple papers, provide a separate supported claim from each requested paper. Do not treat different experimental conditions as equivalent. Use at most three concise claims. Citations must be integer evidence IDs from the evidence lists. Never cite row labels or invent evidence IDs. Numerical claims require evidence supporting the number. If the requested information is not supported, return answerable=false and claims empty. Never invent a result or citation.',model_settings=settings,retries=1)
        @generator.output_validator
        def validate(a):
            if a.answerable != bool(a.claims): raise ModelRetry('answerable must match whether claims exist')
            for c in a.claims:
                if not c.citations or any(t not in refs for t in c.citations):
                    raise ModelRetry(
                        'Invalid citation. Use only these integer evidence IDs: '
                        + str(sorted(refs))
                    )
                if not c.text.strip() or len({refs[t][0] for t in c.citations})!=1: raise ModelRetry('Each nonempty claim must cite one row only')
            if a.answerable and required:
                covered=set()

                for claim in a.claims:
                    for tag in claim.citations:
                        iri,index=refs[tag]
                        row=next(
                            r for r in seen.values()
                            if r['iri']==iri
                        )
                        covered.add(original_sha(
                            row['evidence'][index].get('sha256')
                        ))

                missing=required-covered

                if missing:
                    allowed=[
                        tag for tag,(iri,index) in refs.items()
                        for row in seen.values()
                        if row['iri']==iri
                        and original_sha(
                            row['evidence'][index].get('sha256')
                        ) in missing
                    ]

                    raise ModelRetry(
                        'Answer omits requested source documents: '
                        +str(sorted(media[s]['name'] for s in missing))
                        +'. Review relevant evidence IDs: '
                        +str(allowed)
                        +'. Cite only evidence supporting your claim.'
                    )

            return a
        prompt=(
            question
            +'\\nAllowed integer evidence IDs: '
            +json.dumps(sorted(refs))
            +'\\nRows: '
            +json.dumps(compact,default=str)
        )

        print(
            '[QA] Retrieved source documents:',
            sorted({
                e['paper']
                for row in compact
                for e in row['evidence']
            }),
            file=sys.stderr,
            flush=True
        )
        print('[QA] Prompt characters:',len(prompt),file=sys.stderr,flush=True)

        if len(prompt)>16000:
            return Answer(answerable=False,claims=[],
                          note="Evidence exceeds local QA input budget")

        if required:
            source_map={}

            for tag,(iri,index) in refs.items():
                row=next(
                    r for r in seen.values()
                    if r['iri']==iri
                )

                sha=original_sha(
                    row['evidence'][index].get('sha256')
                )

                if sha in required:
                    source_map.setdefault(
                        media[sha]['name'],[]
                    ).append(tag)

            prompt += (
                '\\nRequired document evidence IDs: '
                +json.dumps(source_map)
            )

            prompt += (
                '\\nExplicitly requested source documents: '
                +json.dumps(sorted(media[s]['name'] for s in required))
                +'\\nAnswer each requested source separately. '
                +'Do not invent claims if evidence is insufficient.'
            )

        started=time.monotonic()
        print('[QA] Starting bounded model request',file=sys.stderr,flush=True)

        a=generator.run_sync(
            prompt,
            usage_limits=UsageLimits(request_limit=2)
        ).output

        print('[QA] Model request completed:',
              round(time.monotonic()-started,2),
              'seconds',file=sys.stderr,flush=True)
        claims=[]
        for c in a.claims:
            iri=refs[c.citations[0]][0]; indexes=sorted({refs[t][1] for t in c.citations}); row=next((r for r in seen.values() if r['iri']==iri),None)
            assert row and all(0<=i<len(row['evidence']) for i in indexes)
            claims.append(Claim(text=c.text,object=iri,evidence=indexes))
        return Answer(answerable=a.answerable,claims=claims,note=a.note)
    from .numerical_citation_guard import enforce_answer

    result = run(question)

    return enforce_answer(
        result,
        tools.get_object,
        emit=lambda status: print(
            "[NUMERICAL CITATION GUARD]",
            status,
            file=sys.stderr,
            flush=True,
        ),
    )
