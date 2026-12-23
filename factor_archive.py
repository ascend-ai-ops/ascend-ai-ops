"""Replay the dispatch development data independently of any later proposal."""
from slot_archive import archived
from factor_review import compare

ORIGIN = ("51367286721","fc5721a75e73b702ddde7d681b96e5684460881d",
          "732634aebfe5db00328e1b3b39a7eaa98b3e8554f17d2f0bbc74df5e37a25aed")


def development():
    return archived(*ORIGIN,review=compare)


HOLDOUT = ("51368664181","82e821d5905884df59340a0dfdda9a9cc33fdd12",
           "96d10b6ff498f73cd65b2784497da7677e8bc58dbb865d92f1ffe02be21adc29")


def holdout():
    from factor_holdout import compare as independent
    return archived(*HOLDOUT,review=independent)


def replay():
    from factor_recovery import drill
    _,_,_,training = development()
    fixed,_,_,evaluation = holdout()
    return dict(development=training,proposals=fixed["plan"]["selections"],
                holdout=evaluation,shadow=drill(training,fixed["plan"]),release=False)


if __name__=="__main__":
    import json
    print(json.dumps(replay(),indent=2))
