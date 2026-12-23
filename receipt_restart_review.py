"""Reconstruct both outcomes without running the writer or trusting its reported charges."""
import json
from pathlib import Path

from alarm_review import require,same
from cut_evidence import ARCHIVE,PIN
from cut_review import fingerprint,reconstruct


def audit(cases):
    archived = json.loads(ARCHIVE.read_bytes())
    require(fingerprint(archived)==PIN and set(cases)=={"before","after"},"wrong source or cases")
    bill,_ = reconstruct(archived["packet"]["order"],archived["rev"],archived["key"])
    book,a,b = [fingerprint([role,bill["book"]])[:32] for role in ("live-test","old","replacement")]
    events = [r[2] for r in bill["history"][:6]]
    result = {}
    for case,limit,exit_code in (("before",4,41),("after",5,43)):
        row = cases[case]
        rows = [[1,a,m,"inserted"] if i<limit else [2,b,m,"inserted"]
                for i,m in enumerate(events)]
        def pos(n):
            return [n,fingerprint(rows[:n])]
        def copy(n,epoch,writer):
            checks = [[book,epoch,writer,*pos(n)]]
            return dict(history=pos(n),generation=[[epoch,writer]],witness=checks,sender=checks)
        state = dict(book=book,epoch=1,writer=a,phase="active",head=pos(limit),plan=fingerprint(events))
        held = dict(state,phase="held")
        grant = dict(state,epoch=2,writer=b)
        denied = dict(stale="inactive or stale grant",held="inactive or stale grant",
                      former="inactive or stale grant",promotion="requires recipient protocol",
                      local="requires recipient protocol",bypass="requires recipient protocol",
                      wrong_receipt="incomplete approval",billing="incomplete approval",
                      operations="incomplete approval",exit_observed="incomplete approval",
                      reused="not held at reviewed position",offline="recipient unavailable",
                      unresolved="outside approved sequence" if limit==4 else "reconcile first",
                      different="conflicting body")
        receipt = dict(position=5,origin=rows[4][:2],result="inserted" if limit==4 else "duplicate",
                       delta=5-limit)
        resolved = dict(receipt=receipt,tail=[rows[4]],state=dict(grant,head=pos(5)))
        reversal = dict(position=6,origin=[2,b],result="inserted",delta=-1)
        race = [reversal,"inactive or stale grant"]
        require(same(row["concurrent"],race) or same(row["concurrent"],race[::-1]),"two winners")
        expected = dict(exit_code=exit_code,old=copy(4,1,a),lost=state,held=held,grant=grant,
                        rejections=denied,recovered=resolved,concurrent=row["concurrent"],
                        again=[dict(reversal,result="duplicate",delta=0)]*2,
                        projections=[copy(6,2,b)]*2,recipient=rows,state=dict(grant,head=pos(6)))
        require(same(row,expected),"inconsistent restart or postings")
        effective = sum(r[2]["units"] for r in row["recipient"])
        require(effective==4,"wrong effective total")
        result[case] = dict(local=4,confirmed=limit,replacement_delta=receipt["delta"],
                            reversal_delta=-1,extra=0,total=effective,rejected=len(denied))
    return dict(cases=result,release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("restart.json").read_bytes())),sort_keys=True))
