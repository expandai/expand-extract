"""One field's continuation, decoded as a generator the caller drives with the model's greedy choices (decode.drive).

The continuation is the one-field reply `{"k": v}` (fields.py). Every pass of the model checks a candidate and gives the
model's own next token, so the reply is exactly the model's greedy reply:
- the tokens the reply's grammar determines (grammar.py) go into the reply as soon as they are determined and are fed with
  the model's last token, so a pass is spent only where the model has a choice;
- the candidate is the heads' draft for the field (from where the reply follows it), else a guess (guesses.py): the end of
  the value here, or the document's text copied after the string the model is writing;
- a candidate token is accepted while it is the model's own greedy choice (or forced); at the first other token the model's
  choice is taken instead and the reply goes on from there.
"""
from dataclasses import dataclass

from expand_extruct.fields import one_field
from expand_extruct.grammar import Forcing, token_texts
from expand_extruct.guesses import Copier, heads_spans, value_end, value_starts
from expand_extruct.reply import target_json

WINDOW = 16  # draft tokens of the next field offered after a guess that the current value ends


def encoder(tok):
    def encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc['input_ids'], enc['offset_mapping']
    return encode


def first_miss(d: list[int], mask: list[bool], choices: list[int]) -> int:
    """Number of leading candidate tokens accepted: a forced one always, another one while it is the model's own choice.
    choices[i] is the model's greedy token after everything before d[i]; it has one more entry than d."""
    assert len(mask) == len(d) == len(choices) - 1, (len(d), len(mask), len(choices))
    return next((i for i, (token, forced, choice) in enumerate(zip(d, mask, choices)) if not forced and token != choice), len(d))


@dataclass
class Feed:
    """What a reply asks of the model's next pass: `ids` are fed (the reply's last tokens that were not fed yet, then the
    candidate tokens) and the model's greedy choice is wanted after each of the last `keep` of them. Before the pass, the
    last `drop` tokens the reply fed in its pass before (candidates the model did not take) leave the cache."""
    ids: list[int]
    keep: int
    drop: int


@dataclass
class Draft:
    """The heads' answer for the field as the reply would write it: the text, its tokens with the piece of text each writes
    (ending with the end-of-turn token), and the heads' answers themselves (the copied guesses read their spans)."""
    text: str
    tokens: list[tuple[int, str]]
    answers: dict


def steps(tok, stop: set[int], end_of_turn: int, request: dict, draft: Draft, forcing: Forcing, max_new: int):
    """One reply's decoding as a generator: it yields a Feed for every pass it needs and is sent the model's greedy choices
    for it (a list of `keep` tokens); it returns what was decoded. The caller owns the model and the cache and feeds the
    prompt; the reply starts empty."""
    fields = request['fields']
    starts = value_starts(tok, draft.text, [token for token, _ in draft.tokens], fields)
    copier = Copier(request['state'], heads_spans(draft.answers))
    draft = draft.tokens
    names = list(fields)
    # reply: the tokens written so far; pending: its last tokens, not fed yet; scanner: where the reply's text stands in the
    # grammar; cursor: the draft token that comes next while the reply is following the draft, else None; spliced: fields
    # whose draft value has been put back once; drop: candidate tokens of the last pass that the model did not take
    reply, pending, scanner, shown = [], [], forcing.start, ''
    cursor, spliced, checks, passes, forced_tokens, drop = 0, set(), [], 0, 0, 0
    first, done = {}, None

    def continued(text: str) -> list[tuple[int, str]]:
        """A text that would follow the reply as (token, piece) pairs: the tokens the tokenizer writes for it after the
        reply's own, when the reply's tokens are the tokenizer's for its text; else the text's tokens on its own."""
        ids, offsets = forcing.encode(shown + text)
        if ids[:len(reply)] != reply:
            return forcing.pieces(text)
        return list(zip(ids, token_texts(shown + text, offsets), strict=True))[len(reply):]

    def write(token: int):
        """A token the model chose: into the reply, and its text into the scanner (by decoding: it has no text of its own)."""
        nonlocal scanner, shown
        reply.append(token)
        text = tok.decode(reply)
        scanner = scanner.feed(text[len(shown):]) if text.startswith(shown) else forcing.start.feed(text)
        shown = text

    while done is None:
        # 1. what must come next goes into the reply now and is fed with the next pass
        tokens, after, complete = forcing.forced(scanner)
        if tokens:
            if cursor is not None:
                cursor = cursor + len(tokens) if [t for t, _ in draft[cursor:cursor + len(tokens)]] == tokens else None
            forced_tokens += len(tokens)
            body = tokens[:-1] if complete else tokens
            reply += body
            pending += body
            scanner, shown = after, tok.decode(reply)
            if complete:
                done = True
                break
        if len(reply) >= max_new:
            done = False
            break
        # 2. a candidate for what follows: the draft from the cursor, the draft put back at a field's value, or a guess
        candidate, kind, key, resume, proposal, copied = [], 'draft', None, None, None, 0
        if cursor is None and scanner.phase == 'space' and names[scanner.field] in starts and names[scanner.field] not in spliced:
            key = names[scanner.field]
            cursor = starts[key]
            spliced.add(key)
        if cursor is not None:
            candidate = draft[cursor:]
        else:
            if scanner.phase == 'string':
                proposal = copier.propose(shown, names[scanner.field], scanner.depth > 0)
            more = proposal.text if proposal is not None else ''
            if proposal is not None and not proposal.closes:  # the document's next tokens, nothing after them
                kind, candidate = 'copy', continued(more)[:proposal.tokens]
                copied = len(candidate)
            elif (end := value_end(shown + more, fields)) is not None:  # the value ends here, or after the copied text
                text, key = end
                kind = 'copy' if more else 'guess'
                candidate = continued(more + text)
                lengths = [len(piece) for _, piece in candidate]
                copied = sum(sum(lengths[:i + 1]) <= len(more) for i in range(len(lengths)))
                if key is None:
                    candidate.append((end_of_turn, ''))
                elif key in starts:
                    resume = min(starts[key] + WINDOW, len(draft) - 1)
                    candidate = candidate + draft[starts[key]:resume]
        kept, mask = forcing.mask(scanner, candidate)
        d = [token for token, _ in candidate[:kept]]
        # 3. one pass: the model's choice after pending and after every candidate token
        choices = yield Feed(pending + d, len(d) + 1, drop)
        passes += 1
        accepted = first_miss(d, mask, choices)
        if d:
            checks.append({'from_key': key, 'draft_tokens': len(d), 'accepted': accepted, 'kind': kind, 'forced': sum(mask[:accepted]),
                           **({'copied': copied, 'copied_accepted': min(accepted, copied)} if kind == 'copy' else {})})
        if proposal is not None:
            copier.observe(proposal, copied, len(d), accepted)
        if passes == 1:  # of the whole draft, what stands in the reply after the first check (its forced start included)
            first = {'accepted': len(reply) + accepted, 'whole': accepted == len(d) and bool(d) and d[-1] == end_of_turn}
        forced_tokens += sum(mask[:accepted])
        reply += d[:accepted]
        scanner = scanner.feed(''.join(piece for _, piece in candidate[:accepted]))
        shown = tok.decode(reply)
        drop = len(d) - accepted
        pending = []
        if accepted == len(d) and d and d[-1] == end_of_turn:
            reply, done = reply[:-1], True
            break
        if kind != 'draft':
            cursor = resume if accepted == len(candidate) else None
            if accepted == len(candidate) and key is not None:
                spliced.add(key)  # the guess wrote this key, so the reply will not stand at it again
        elif cursor is not None:
            cursor += accepted
        # 4. the model's choice at the first place the candidate did not cover, if the model has a choice there
        nxt = choices[accepted]
        if forcing.forced(scanner)[0]:  # step 1 writes what is determined, whatever the model chose
            continue
        if nxt in stop:
            done = True
            break
        following = cursor is not None and cursor < len(draft) and draft[cursor][0] == nxt
        write(nxt)
        pending = [nxt]
        cursor = cursor + 1 if following else None
    return {'reply': reply, 'done': done, 'passes': passes, 'checks': checks, 'forced_tokens': forced_tokens,
            'chosen_tokens': len(reply) + done - forced_tokens, 'accepted_all': sum(c['accepted'] for c in checks), **first}


def drive(branches, replies: dict[int, object]) -> tuple[dict[int, dict], list[int]]:
    """Run every field's decoding loop (steps generators, by field index) in lockstep on `branches` (decode.Branches:
    advance(drops, feeds) -> per field the model's greedy choices): (per field what its loop returned, the tokens fed per pass)."""
    feeds = {field: next(reply) for field, reply in replies.items()}
    assert all(feed.drop == 0 for feed in feeds.values())
    done, widths, drops = {}, [], {}
    while feeds:
        choices = branches.advance(drops, {field: feed.ids for field, feed in feeds.items()})
        widths.append(sum(len(feed.ids) for feed in feeds.values()))
        following, drops = {}, {}
        for field, feed in feeds.items():
            try:
                following[field] = replies[field].send(choices[field][len(feed.ids) - feed.keep:])
                drops[field] = following[field].drop
            except StopIteration as finished:
                done[field] = finished.value
                drops[field] = len(feed.ids)  # a finished field's last tokens are nobody's context
        feeds = following
    return done, widths


def field_loops(loaded, request: dict, answers: dict, max_new: int) -> dict[int, object]:
    """Per field of the request, its decoding loop with the heads' answer for it as its draft (`loaded`: model.Loaded, or
    anything with its tokenizer `tok`, `stop` tokens and `end_of_turn` token)."""
    tok, out = loaded.tok, {}
    for index, name in enumerate(request['fields']):
        one = one_field(request, name)
        forcing = Forcing(one['fields'], encoder(tok), loaded.end_of_turn)
        text = target_json(one, {name: answers[name]}, whole_as_int=True)
        draft = Draft(text, forcing.pieces(text) + [(loaded.end_of_turn, '')], {name: answers[name]})
        out[index] = steps(tok, loaded.stop, loaded.end_of_turn, one, draft, forcing, max_new)
    return out
