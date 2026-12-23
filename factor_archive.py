"""Replay the dispatch development data independently of any later proposal."""
from slot_archive import archived
from factor_review import compare

ORIGIN = ("51367286721","fc5721a75e73b702ddde7d681b96e5684460881d",
          "732634aebfe5db00328e1b3b39a7eaa98b3e8554f17d2f0bbc74df5e37a25aed")


def development():
    return archived(*ORIGIN,review=compare)
