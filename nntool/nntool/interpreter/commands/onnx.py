# Copyright (C) 2020  GreenWaves Technologies, SAS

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

import math
from nntool.interpreter.nntool_shell_base import NNToolShellBase
from nntool.utils.operator_coverage import help_onnx

class HelpOnnxCommand(NNToolShellBase):
    def help_onnx(self):
        table, counts_by_domain = help_onnx()
        self.pfeedback("Supported operators and versions")
        self.pfeedback(table.draw()+'\n')
        self.pfeedback(f"{counts_by_domain[''][0]}/{counts_by_domain[''][1]} operators {math.ceil(100*counts_by_domain[''][0]/counts_by_domain[''][1])}% coverage")
