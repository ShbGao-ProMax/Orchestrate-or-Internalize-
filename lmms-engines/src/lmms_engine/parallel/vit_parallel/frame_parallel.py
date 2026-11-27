
from typing import Any, Callable


def wrap_vit_forward(
    input_dispatch: Callable[..., Any],
    orig_forward: Callable[..., Any],
    output_dispatch: Callable[..., Any],
) -> Callable[..., Any]:

    def wrapped(*args, **kwargs):
        new_args, new_kwargs, ctx = input_dispatch(*args, **kwargs)
        out = orig_forward(*new_args, **new_kwargs)
        return output_dispatch(out, ctx)

    return wrapped
