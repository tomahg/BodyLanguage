# Brainfuck interpreter
# Does not implement input (,)
# The input code split over multiple lines with space
# Each call to step returns the char index + line index of a non-space command + any output
# When the end of the program is reaced (False, c, l, '') is returned

import time

class Visualnterpreter:
    code = []
    jumpmap = {}
    cells = []
    cell_pointer = 0
    code_pointer_char = 0
    code_pointer_line = 0
    finished = False
    # Shortest wall-clock time between two executed commands, set from bodyfuck.py.
    # Timing in seconds rather than frames keeps execution speed the same whether
    # the render loop is fast or bogged down by a large external display.
    step_interval_seconds = 0.15
    loop_step_interval_seconds = 0.05
    last_step_time = 0.0
    in_loop_level = 0
    last_movement_forward = True
    history = []

    def build_jumpmap(self):
        self.jumpmap = {}
        temp_jumpstack, jumpmap = [], {}
        for line_number, code_line in enumerate(self.code):
            for char_number, command in enumerate(code_line):
                if command == '[': 
                    temp_jumpstack.append((char_number, line_number))
                if command == ']':
                    if len(temp_jumpstack) == 0:
                        #print('Syntax error: Can\'t close a loop that hasn\'t started yet!')
                        return False, (line_number, char_number)
                    start = temp_jumpstack.pop()
                    jumpmap[start] = (char_number, line_number)
                    jumpmap[(char_number, line_number)] = start
        if len (temp_jumpstack) > 0:
            (char_number, line_number) = temp_jumpstack.pop()
            #print('Syntax error: Unclosed loop detected!')
            return False, (line_number, char_number)
        self.jumpmap = jumpmap
        return True, (0, 0)

    def input_code(self, code):
        self.code = code

    def prepare_code(self):
        ok, (l, c) = self.build_jumpmap()
        if not ok:
            return False, (l, c)
        self.cells = []
        self.cell_pointer = 0
        self.code_pointer_char = -1
        self.code_pointer_line = 0
        self.last_step_time = 0.0
        self.finished = False
        self.in_loop_level = 0
        self.history = []
        return True, (l, c)

    def step(self, single_step = False):
        # No code
        if len(self.code) == 0:
            #print('No code to execute')
            return True, False, 0, 0, ''

        # Step, step, step
        # Inside a loop the shorter interval applies, so loops do not crawl
        now = time.perf_counter()
        interval = self.loop_step_interval_seconds if self.in_loop_level > 0 else self.step_interval_seconds
        if not single_step and now - self.last_step_time < interval:
            return False, False, self.code_pointer_char, self.code_pointer_line, ''
        else:
            self.last_step_time = now
            if self.code_pointer_char == None:
                self.code_pointer_char = 0
                self.code_pointer_line = 0
            elif len(self.code) > self.code_pointer_line and self.code_pointer_char < len(self.code[self.code_pointer_line]) - 1:
                self.code_pointer_char += 1
            elif self.code_pointer_line < len(self.code):
                self.code_pointer_char = 0
                self.code_pointer_line += 1

        # Point past last line
        if self.code_pointer_line >= len(self.code) or self.code_pointer_char >= len(self.code[self.code_pointer_line]):
            self.code_pointer_char = len(self.code[self.code_pointer_line - 1])
            self.code_pointer_line = len(self.code) - 1
            return True, True, self.code_pointer_char, self.code_pointer_line, ''       

        command = self.code[self.code_pointer_line][self.code_pointer_char]

        # Handle formatted with single spaces, never double
        if command == ' ':
            self.code_pointer_char += 1
            command = self.code[self.code_pointer_line][self.code_pointer_char]

        char = self.code_pointer_char
        line = self.code_pointer_line
        output = ''

        if command == ">":
            self.cell_pointer += 1           

        # Dynamically add more cells as needed
        while self.cell_pointer >= len(self.cells):
            self.cells.append(0)

        if command == "<":
            if self.cell_pointer <= 0:
                self.cell_pointer = 0
            else: 
                self.cell_pointer -= 1

        if command == "+":
            self.cells[self.cell_pointer] += 1 
            if self.cells[self.cell_pointer] > 255:
                self.cells[self.cell_pointer] = 0

        if command == "-":
            self.cells[self.cell_pointer] -= 1
            if self.cells[self.cell_pointer] < 0:
                self.cells[self.cell_pointer] = 255

        if command == "[":
            if self.cells[self.cell_pointer] == 0: 
                if (char, line) not in self.jumpmap:
                    return True, False, char, line, ''
                self.code_pointer_char, self.code_pointer_line = self.jumpmap[(char, line)]
            else:
                self.in_loop_level += 1

        if command == "]":
            if self.cells[self.cell_pointer] != 0: 
                # No matching bracket: the loop has nowhere to jump back to
                if (char, line) not in self.jumpmap:
                    return True, False, char, line, ''
                self.code_pointer_char, self.code_pointer_line = self.jumpmap[(char, line)]
            else:
                self.in_loop_level -= 1

        if command == ".": 
            output = chr(self.cells[self.cell_pointer])

        self.last_movement_forward = True
        return False, True, self.code_pointer_char, self.code_pointer_line, output

    def is_valid_position(self, char_number, line_number):
        # A position a pointer can legally stand on. One past the end of a line
        # counts, because that is where a program that has run to its end rests
        if char_number == None or line_number == None:
            return False
        if line_number < 0 or line_number >= len(self.code):
            return False
        return 0 <= char_number <= len(self.code[line_number])

    def clamp_to_code(self):
        # The code was edited while a program was standing in it. Positions that
        # pointed at commands which are gone now have nowhere to stand, so they
        # are dropped, and the pointer follows the last position that survived.
        # Cells and output are left alone: deleting a command does not un-run it.
        self.history = [entry for entry in self.history
                        if self.is_valid_position(entry[2], entry[3])]
        if self.is_valid_position(self.code_pointer_char, self.code_pointer_line):
            return
        if len(self.history) > 0:
            self.code_pointer_char = self.history[-1][2]
            self.code_pointer_line = self.history[-1][3]
        elif len(self.code) > 0:
            self.code_pointer_char = len(self.code[-1])
            self.code_pointer_line = len(self.code) - 1
        else:
            self.code_pointer_char = None
            self.code_pointer_line = None

    def history_append(self, historic_output):
        if self.code_pointer_line < len(self.code) and self.code_pointer_char <= len(self.code[self.code_pointer_line]):
            self.history.append((False, False, self.code_pointer_char, self.code_pointer_line, self.cell_pointer, self.cells[:], historic_output))
  
    def step_back(self):
        if len(self.history) < 2:
            self.code_pointer_char = None
            self.code_pointer_line = None
            self.cell_pointer = 0
            self.cells = []
            return False, False, None, None, ''
        finished, remember, char, line, cell_pointer, cells, output = self.history[-2]
        self.code_pointer_char = char
        self.code_pointer_line = line
        self.cell_pointer = cell_pointer
        self.cells = cells[:]

        _ = self.history.pop()
        self.last_movement_forward = False
        return (finished, remember, char, line, output)
