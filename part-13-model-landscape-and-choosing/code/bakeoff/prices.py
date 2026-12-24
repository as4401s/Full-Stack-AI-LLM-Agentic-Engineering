"""prices.py - the price arithmetic of a model deployment, small enough to check by hand."""


def cost_per_request(in_tokens, out_tokens, in_price, out_price):
    """US dollars for one request; prices are per million tokens."""
    return in_tokens * in_price / 1_000_000 + out_tokens * out_price / 1_000_000


def cost_per_day(requests, in_tokens, out_tokens, in_price, out_price):
    """US dollars per day for `requests` requests of the same size."""
    return requests * cost_per_request(in_tokens, out_tokens, in_price, out_price)


def cascade_cost_per_day(requests, share_escalated, small_day, big_day, small_calls=2):
    """Every request goes to the small model `small_calls` times; the share that is escalated also goes to the big model."""
    return small_calls * small_day + share_escalated * big_day
