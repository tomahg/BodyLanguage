MAX_STEPS = 100_000

class LiveInterpreter:
    """Runs all the code instantly on every edit. Stops at [ until the loop is closed."""

    def __init__(self):
        self.code = None
        self.edit('')

    def edit(self, code):
        if code == self.code:
            return
        self.code = code
        self.position = 0
        self.cell_pointer = 0
        self.cells = [0] * 8
        self.output = ''

        loops, unclosed = {}, []
        for i, command in enumerate(code):
            if command == '[':
                unclosed.append(i)
            elif command == ']' and unclosed:
                start = unclosed.pop()
                loops[start], loops[i] = i, start

        # The limit keeps endless loops from freezing the video
        for _ in range(MAX_STEPS):
            if self.position == len(code):
                return
            command = code[self.position]
            if command in '[]' and self.position not in loops:
                return
            self.step(command, loops)

    def step(self, command, loops):
        value = self.cells[self.cell_pointer]
        if command == '>':
            self.cell_pointer += 1
            if self.cell_pointer == len(self.cells):
                self.cells.append(0)
        elif command == '<':
            self.cell_pointer = max(0, self.cell_pointer - 1)
        elif command == '+':
            self.cells[self.cell_pointer] = (value + 1) % 256
        elif command == '-':
            self.cells[self.cell_pointer] = (value - 1) % 256
        elif command == '.':
            self.output += chr(value)
        elif (command == '[') == (value == 0):
            self.position = loops[self.position]
        self.position += 1
