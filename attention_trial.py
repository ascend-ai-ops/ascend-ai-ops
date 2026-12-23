"""One frozen implementation per fresh container. Use unchanged CPU placement."""
import os
from cpu_sharing import run_trial

if __name__=="__main__":
    name = os.environ["IMPLEMENTATION"]
    if name not in ("last","table") or int(os.environ["TRIAL"])!=0:
        raise ValueError("unexpected engine trial")
    run_trial("free",0,False,decoder_variant=name)
