"""Admission for single-token decode and full-prompt prefill."""


def running_limit(active, capacity, budget, waiting):
    if active >= capacity:
        return capacity
    remaining = budget - active
    for request in waiting:
        remaining -= len(request.prompt_token_ids)
        if remaining < 0:
            break
        active += 1
        if active == capacity:
            break
    return active
