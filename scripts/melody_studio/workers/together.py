"""Let one speech model answer several windows of a song at the same time.

Every window still goes through faster-whisper's own loop. Only the requests to the model are gathered, so the
method and its settings do not change, but the graphics card is used far better than with one window at a time.
"""
from threading import Condition, Thread

import numpy as np

MOST = 4            # windows per request. Eight fill a card with 8 GB, and are not needed for most of the gain.


def key_of(kind, options):
    return kind, repr(sorted(options.items(), key=lambda item: item[0]))


def for_the_model(features):
    import ctranslate2
    return ctranslate2.StorageView.from_array(np.ascontiguousarray(features))


class Together:
    """Stands in for the CTranslate2 model. A request waits until every unfinished window has one."""

    def __init__(self, model, most=MOST, pack=for_the_model):
        self.model, self.most, self.pack = model, most, pack
        self.turn, self.active, self.waiting = Condition(), 0, []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def encode(self, features, to_cpu=False):
        return features                         # the model encodes them itself, as part of the next request

    def generate(self, features, prompts, **options):
        return self.ask(key_of('generate', dict(options, prompt=len(prompts[0]))), features, (prompts[0], options))

    def align(self, features, start, tokens, frames, **options):
        return self.ask(key_of('align', dict(options, start=start)), features, (start, tokens, frames, options))

    def ask(self, key, features, rest):
        request = dict(key=key, features=np.asarray(features), rest=rest)
        with self.turn:
            self.waiting.append(request)
            self.go_on()
            while 'answer' not in request and 'error' not in request:
                self.turn.wait()
        if 'error' in request:
            raise request['error']
        return request['answer']

    def go_on(self):
        """Answer everything once no window is still working by itself. Called with the lock held."""
        if not self.waiting or len(self.waiting) < self.active:
            return
        requests, self.waiting, groups = self.waiting, [], {}
        for request in requests:
            groups.setdefault(request['key'], []).append(request)
        for group in groups.values():
            self.split(group)
        self.turn.notify_all()

    def split(self, requests):
        while requests:                         # self.most can shrink on the way
            part, requests = requests[:self.most], requests[self.most:]
            self.answer(part)

    def answer(self, requests):
        try:
            answers = self.call(requests, self.pack(np.concatenate([r['features'] for r in requests])))
        except Exception as error:
            if len(requests) > 1:               # for example, a game has taken the graphics memory
                self.most = max(1, len(requests)//2)
                self.split(requests)
            else:
                requests[0]['error'] = error
            return
        for request, answer in zip(requests, answers):
            request['answer'] = [answer]

    def call(self, requests, features):
        rest = [r['rest'] for r in requests]
        if requests[0]['key'][0] == 'generate':
            return self.model.generate(features, [prompt for prompt, _ in rest], **rest[0][1])
        return self.model.align(features, rest[0][0], [tokens for _, t, _, _ in rest for tokens in t],
                                [frames for _, _, frames, _ in rest], **rest[0][3])

    def run(self, jobs):
        """The results of the jobs in their order. Each job is a function that uses the model."""
        results, errors = [None]*len(jobs), []
        def work(i):
            try:
                results[i] = jobs[i]()
            except Exception as error:
                errors.append(error)
            finally:
                with self.turn:
                    self.active -= 1
                    self.go_on()
        self.active = len(jobs)
        threads = [Thread(target=work, args=(i,)) for i in range(len(jobs))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return results


def windows_together(model, jobs):
    """Run the jobs with model's requests gathered. model is a faster-whisper WhisperModel."""
    alone = model.model
    model.model = Together(alone)
    try:
        return model.model.run(jobs)
    finally:
        model.model = alone
