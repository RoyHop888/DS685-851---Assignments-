import json

def evidence_list(value):
    if value is None:
        return []
    if isinstance(value,str):
        value=json.loads(value)
    if not isinstance(value,list):
        raise ValueError("Expected evidence list")
    return value

def merge_evidence(existing,incoming):
    result=[]
    seen=set()
    for item in evidence_list(existing)+evidence_list(incoming):
        key=json.dumps(item,sort_keys=True,ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result

def merge_description(existing,incoming):
    parts=[]
    for value in (existing,incoming):
        if value:
            for part in value.split("\n\n"):
                part=part.strip()
                if part and part not in parts:
                    parts.append(part)
    return "\n\n".join(parts)

def merge_record(existing,incoming):
    result=dict(existing)
    for key,value in incoming.items():
        if key in ("iri","type","team") and key in result and result[key]!=value:
            raise ValueError("Identity conflict: "+key)
        if key=="evidence":
            result[key]=merge_evidence(result.get(key),value)
        elif key=="description":
            result[key]=merge_description(result.get(key),value)
        elif result.get(key) is None:
            result[key]=value
        elif value is not None and result[key]!=value:
            raise ValueError("Metadata conflict: "+key)
    return result
