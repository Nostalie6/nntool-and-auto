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

from io import TextIOBase
import re

QUOTE = lambda s: '"'+s+'"'


class CodeBlock():
    class CommentWriter():
        def __init__(self, cb, max_len) -> None:
            self._cb = cb
            self._max_len = max_len
            self.reset()

        def write(self, comment):
            for elem in comment.split(' '):
                if self._cur_len + len(elem) + 1 > self._max_len:
                    self.end()
                self._cur_line.append(elem)
                self._cur_len += len(elem) + 1

        def end(self):
            self._cb.write(f'// {" ".join(self._cur_line)}')
            self.reset()

        def reset(self):
            self._cur_line = []
            self._cur_len = len(self._cb.get_indent()) + 3

    def __init__(self, starting_indent=0, indent_char="    "):
        self._indent = starting_indent
        self._indent_char = indent_char
        self._lines = []

    @property
    def lines(self):
        return self._lines

    def indent(self):
        self._indent += 1
        return self

    def deindent(self):
        self._indent -= 1
        return self

    def get_indent(self):
        return self._indent_char * self._indent

# pylint: disable=invalid-name
    def nl(self):
        self._lines.append("")
        return self

    def write(self, fmt, *args):
        fmt = self.get_indent() + fmt
        if args:
            self._lines.append(fmt.format(*args))
        else:
            self._lines.append(fmt)
        return self

    def append(self, fmt, *args):
        if not self._lines:
            return self.write(fmt, *args)

        if args:
            self._lines[-1] += fmt.format(*args)
        else:
            self._lines[-1] += fmt
        return self

    def write_lines(self, lines):
        indent = self.get_indent()
        for line in lines.split('\n'):
            self._lines.append(indent + line)
        return self

    def start_long_comment(self, max_len=80):
        return CodeBlock.CommentWriter(self, max_len)

    def comment(self, fmt, *args):
        fmt = self.get_indent() + '// ' + fmt
        if args:
            self._lines.append(fmt.format(*args))
        else:
            self._lines.append(fmt)

        return self

    def substitute(self, lines: str, subs: dict):
        regex_switch = re.compile(r"^(?P<TOK>(?:>>)|(?:<<))(?P<NEG>(?:NOT +)|)(?P<TYPE>[\w_]+)(?P=TOK)(?P<REST>.*)$")
        regex_sub = re.compile(r"\[\[\[([\w_]+)\]\]\]")
        switch_stack = []
        for line in lines.splitlines():
            switch_match = regex_switch.match(line)
            if switch_match:
                tok_type = switch_match.group("TYPE")
                # state is True if enabled False if not and None if disabled by a parent condition
                if switch_match.group("TOK") == ">>":
                    if tok_type == "ELSE":
                        assert switch_stack, f"substitute syntax error (ELSE without condition) at {line}"
                        cur_state = switch_stack[-1][1]
                        new_state = None if cur_state is None else not cur_state
                        switch_stack[-1] = (switch_stack[-1][0], new_state)
                    else:
                        if switch_stack and not switch_stack[-1][1]:
                            state = None
                        else:
                            state = subs.get(tok_type, False)
                            if switch_match.group("NEG"):
                                state = not state
                        switch_stack.append((tok_type, state))
                else:
                    assert switch_stack, f"substitute syntax error (END without condition) at {line}"
                    top = switch_stack.pop()
                    assert top[0] == tok_type, f"substitute syntax error (expecting {top[0]} not {tok_type}) at {line}"
                line = switch_match.group("REST")
            if switch_stack and not switch_stack[-1][1]:
                continue

            sub_match = regex_sub.search(line)
            while sub_match:
                tok_type = sub_match.group(1)
                if tok_type in ["INDENT", "DEINDENT"]:
                    line = line.replace(sub_match.group(0), "")
                    if tok_type == "INDENT":
                        self.indent()
                    else:
                        self.deindent()
                elif tok_type not in subs:
                    assert False, f"substitute syntax error ({tok_type} not found in subs) at {line}"
                else:
                    line = line.replace(sub_match.group(0), str(subs[tok_type]))
                sub_match = regex_sub.search(line)
            if line:
                self.write(line)
        return self

    def __str__(self):
        return '\n'.join(self._lines)

class StreamCodeBlock():
    class CommentWriter():
        def __init__(self, cb: 'StreamCodeBlock', max_len) -> None:
            self._cb = cb
            self._max_len = max_len
            self.reset()

        def write(self, comment):
            for elem in comment.split(' '):
                if self._cur_len + len(elem) + 1 > self._max_len:
                    self.end()
                self._cur_line.append(elem)
                self._cur_len += len(elem) + 1

        def end(self):
            self._cb.write(f'// {" ".join(self._cur_line)}')
            self.reset()

        def reset(self):
            self._cur_line = []
            self._cur_len = len(self._cb.get_indent()) + 3

    def __init__(self, stream: TextIOBase, starting_indent=0, indent_char="    ", line_comment='//'):
        self._indent = starting_indent
        self._indent_char = indent_char
        self._stream = stream
        self._line_comment = line_comment


    def indent(self):
        self._indent += 1
        return self

    def deindent(self):
        self._indent -= 1
        return self

    def get_indent(self):
        return self._indent_char * self._indent

# pylint: disable=invalid-name
    def nl(self):
        self._stream.write("\n")
        return self

    def write(self, line, nl='\n', indent=True):
        indent = self.get_indent() if indent else ''
        line = f'{indent}{line}{nl}'
        self._stream.write(line)
        return self

    def write_lines(self, lines):
        if isinstance(lines, str):
            lines=lines.split('\n')
        for line in lines:
            self.write(line)
        return self

    def start_long_comment(self, max_len=80):
        return CodeBlock.CommentWriter(self, max_len)

    def comment(self, line):
        line = f'{self.get_indent()}{self._line_comment} {line}\n'
        self._stream.write(line)
        return self
