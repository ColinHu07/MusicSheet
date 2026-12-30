"""One process for several steps, so that its libraries are loaded once. The pipeline asks, serve() answers."""
import json
import os
import subprocess
import sys
import traceback


class Helper:
    def __init__(self, command, log, **options):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                        text=True, encoding='utf-8', **options)

    def ask(self, *request):
        """Run one step and wait for it. Raises CalledProcessError if it failed or the process is gone."""
        try:
            self.process.stdin.write(json.dumps([str(part) for part in request])+'\n')
            self.process.stdin.flush()
            answer = self.process.stdout.readline().strip()
        except OSError:
            answer = ''
        if answer != 'done':
            raise subprocess.CalledProcessError(self.process.poll() or 1, request[0])

    def close(self):
        """Its memory is free when this returns."""
        for end in (self.process.stdin, self.process.stdout):
            try:
                end.close()
            except OSError:
                pass
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def serve(steps):
    """Answer requests until the pipeline closes its end. Everything the steps print goes to the log."""
    answers = os.fdopen(os.dup(1), 'w', encoding='utf-8')
    os.dup2(2, 1)
    for line in sys.stdin:
        name, *rest = json.loads(line)
        try:
            steps[name](*rest)
            answer = 'done'
        except (Exception, SystemExit):
            traceback.print_exc()
            answer = 'failed'
        sys.stdout.flush()
        answers.write(answer+'\n')
        answers.flush()
