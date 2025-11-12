# Copyright (C) 2022  GreenWaves Technologies, SAS

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from typing import Any, Mapping, Sequence, TYPE_CHECKING

from nntool.graph.matches.matches import get_matches
from nntool.graph.types.constant_input import ConstantInputNode
from nntool.quantization.verify_quantization import verify_quantization

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph


def fusions(
        nngraph: 'NNGraph',
        *match_names,
        no_postprocess: bool = False,
        exclude_match_names: Sequence[str] = None,
        options: Mapping[str, Any] = None,
        debug_func=None):
    state = ConstantInputNode.save_compression_state(nngraph)
    try:
        match_group = get_matches(*match_names, opts=options, debug_func=debug_func)
        while match_group:
            if exclude_match_names:
                match_group.exclude_matches(*exclude_match_names)
            nngraph.add_dimensions(quiet=True)
            match_group.match(nngraph)
            nngraph.add_dimensions(quiet=True)
            if no_postprocess:
                break
            if match_group.run_qtune:
                nngraph.quantize(None)
            if match_group.run_adjust:
                nngraph.adjust_order()
            if match_group.run_again:
                match_group = get_matches(*match_group.run_again, opts=options, debug_func=debug_func)
            else:
                match_group = None

        if nngraph.quantization and verify_quantization(nngraph):
            nngraph.quantize(None)
            problems = verify_quantization(nngraph)
            if problems:
                problems = "\n".join(problems)
                raise ValueError(
                    f'quantization issue after fusions\n{problems}\n')
    finally:
        ConstantInputNode.restore_compression_state(nngraph, state)
