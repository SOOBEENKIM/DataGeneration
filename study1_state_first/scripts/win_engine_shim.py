"""Process-local compatibility shim for running mostlyai-engine 1.0.4 on Windows (this PC), 2026-12-01.

With numpy 1.x on Windows the default integer is 32-bit, so the engine's check `vals.dtype == int` in
`_common.encode_slen_sidx_sdec` fails for the 64-bit sequence-index series it is given (on the Linux server the same check passes).
The shim hands the function a series it accepts and returns 64-bit integer columns, i.e. exactly what the Linux run produces.
Nothing in the installed library is edited; call `apply()` once before generating or encoding. Not a model change.
"""
import functools


def apply():
    import mostlyai.engine._common as common
    import mostlyai.engine._tabular.encoding as encoding
    import mostlyai.engine._tabular.generation as generation
    original = common.encode_slen_sidx_sdec
    if getattr(original, "_win_shim", False):
        return

    @functools.wraps(original)
    def encode_slen_sidx_sdec(vals, max_seq_len, prefix=""):
        return original(vals.astype("int64[pyarrow]"), max_seq_len, prefix).astype("int64")

    encode_slen_sidx_sdec._win_shim = True
    for module in (common, encoding, generation):
        module.encode_slen_sidx_sdec = encode_slen_sidx_sdec
