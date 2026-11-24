def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    out = []
    for d in dims:
        out.extend([d > 0] * abs(d))
    return tuple(out)


def delta_dims() -> list[int]:
    return [i for i, b in enumerate(make_bool_mask(-3, 3, -1, 7, -1, 7, -1)) if b]
