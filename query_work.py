"""Dense arithmetic count for the single-block, two-token CPU decoder, not a latency model."""
from collections import Counter


def decoder_steps(incremental, batch):
    """Yield dense MAC by prefix. The second call consumes the first output."""
    # Shapes are fixed by the pinned Ray-Ascend ci/cpu_sequence.py model.
    width,hidden,vocab = 32,64,4
    for index,length in enumerate((4,5)):
        query = 1 if incremental else length
        kv = 1 if incremental and index else length
        terms = dict(query=query*width*width,kv=2*kv*width*width,
                     attention=2*query*length*width,out=query*width*width,
                     feed_forward=2*query*width*hidden,logits=query*width*vocab)
        yield length, {k:n*batch for k,n in terms.items()}


def operations(incremental):
    counts = Counter()
    for _, terms in decoder_steps(incremental, batch=16):
        counts.update(terms)
    return dict(counts)


def report():
    result = {}
    for label,mode in (("full",False),("last",True)):
        terms = operations(mode)
        per_call = sum(terms.values())
        # 60 originals plus 60 retries, one multiply and one addition per MAC.
        result[label] = dict(mac=terms,mac_per_call=per_call,burst_flop=240*per_call,
                             required_flop_per_s=12_000*per_call)
    return result


if __name__=="__main__":
    print(report())
