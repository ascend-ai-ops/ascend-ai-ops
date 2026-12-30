# SPDX-License-Identifier: MIT
"""Install immutable mixed-mode source references next to rt_mod_ascend.cc."""
from hashlib import sha256
from pathlib import Path
import sys

RESERVE = Path(__file__).resolve().parent.parent
LICENSE = RESERVE.parents[3] / "LICENSE.tilelang"
PINS = {
    "prefill": "ed4bbed4577f8c4c1a8e22383c0ac9924c2c25e09fa3eafada5719808246a783",
    "decode": "9228298b6e01ce3fcc17662220cae9687589bd6b252f238129aad7fb59823e04",
}


def install(source):
    text = "".join("// " + line + "\n" for line in LICENSE.read_text().splitlines())
    text += "#pragma once\n"
    for label, digest in PINS.items():
        unit = (RESERVE / "evidence/generated" / f"{label}.cc").read_bytes()
        if sha256(unit).hexdigest() != digest or b')GDN"' in unit or b"\0" in unit:
            raise ValueError(f"unapproved mixed kernel for {label}")
        text += f'inline constexpr char kGdnMixed{label.title()}[] = R"GDN('
        text += unit.decode("ascii") + ')GDN";\n'
    path = source / "src/target/gdn_vector_units.h"
    path.write_text(text)
    return path


if __name__ == "__main__":
    install(Path(sys.argv[1]))
