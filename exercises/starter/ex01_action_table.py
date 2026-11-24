"""E0-E2: expand the delta-mask spec (-3, 3, -1, 7, -1, 7, -1) and list delta dims."""


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Positive n -> n True; negative n -> n False."""
    raise NotImplementedError  # TODO


def delta_dims() -> list[int]:
    """Indices that are delta-converted under the production spec."""
    raise NotImplementedError  # TODO
