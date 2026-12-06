import re
from decimal import Decimal

PATTERN = r"(?<![\w.])(\d+(?:\.\d+)?)\s*[- ]?\s*(billion|million|trillion|[BMT])\s*[- ]?\s*parameters?\b"
SCALES = {"b":10**9,"billion":10**9,"m":10**6,"million":10**6,"t":10**12,"trillion":10**12}

def parameter_counts(text):
    return {Decimal(number)*SCALES[unit.lower()] for number,unit in re.findall(PATTERN,text,re.IGNORECASE)}

def verify_parameter_count(claim,evidence):
    proposed=parameter_counts(claim)
    observed=parameter_counts(evidence)
    if len(proposed)!=1 or len(observed)!=1:
        return False
    return proposed==observed
