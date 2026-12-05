"""A tab as a PDF in the notation guitarists read: fret numbers on six lines, an arc from note to note for a
hammer-on (H) or pull-off (P), a slanted line for a slide, an arrow for a bend, P.M. over palm-muted notes and x for a
dead note. Notes are spaced evenly, one column per pluck or chord; no rhythm is drawn.

Notes are dicts with start, end, string (1 = high e), fret and optionally techniques (the marks of gtp.takes).
"""

from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as Curve

from gtp import takes

PAGE_W, PAGE_H = 8.5, 11.0
LEFT, RIGHT, TOP, BOTTOM = 0.95, 7.9, 0.7, 0.6
STRING_GAP = 0.21
# Room over a system's top string for the top string's arcs, the palm-mute lane and the time label.
HEAD, FOOT = 0.46, 0.22
SYSTEM = HEAD + 5 * STRING_GAP + FOOT
SAME_PLUCK = 0.03
# As the riff page: a slide or slur links back to the previous note on its string only if that note ended at most
# this long before.
LINK_GAP = 1.5
INK, GREY = '#1d1d1f', '#77777d'
STANDARD = [64, 59, 55, 50, 45, 40]
PITCH_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
LEGEND = 'H hammer-on   P pull-off   slanted line: slide   arrow: bend   P.M. palm mute   x dead note'


def columns(notes):
    """Notes in time order, grouped into plucks: notes starting within SAME_PLUCK of the one before share a column."""
    out = []
    for n in sorted(notes, key=lambda n: (n['start'], n['string'])):
        if out and n['start'] - out[-1][-1]['start'] <= SAME_PLUCK:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def links(notes):
    """id(note) -> the previous note on its string, when close enough to draw a slur or slide from."""
    prev, last = {}, {}
    for n in sorted(notes, key=lambda n: n['start']):
        p = last.get(n['string'])
        if p is not None and n['start'] - p['end'] <= LINK_GAP:
            prev[id(n)] = p
        last[n['string']] = n
    return prev


def marks(n):
    return n.get('techniques') or []


class Page:
    def __init__(self):
        self.fig = Figure(figsize=(PAGE_W, PAGE_H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(PAGE_H, 0)
        self.ax.axis('off')

    def line(self, xs, ys, **kw):
        self.ax.plot(xs, ys, color=kw.pop('color', INK), lw=kw.pop('lw', 0.8), solid_capstyle='round', **kw)

    def text(self, x, y, s, **kw):
        kw = {'ha': 'center', 'va': 'center', 'fontsize': 9, 'color': INK} | kw
        return self.ax.text(x, y, s, **kw)

    def arc(self, x0, x1, y, rise):
        path = Curve([(x0, y), ((x0 + x1) / 2, y - 2 * rise), (x1, y)], [Curve.MOVETO, Curve.CURVE3, Curve.CURVE3])
        self.ax.add_patch(PathPatch(path, fill=False, ec=INK, lw=0.8))

    def system(self, top, cols, pitch, prev, time_label):
        """One line of tab with its top string at `top`; `cols` are its columns, `pitch` their spacing."""
        ys = [top + s * STRING_GAP for s in range(6)]
        for s, y in enumerate(ys):
            self.line([LEFT, RIGHT], [y, y], lw=0.5, color=GREY)
            self.text(LEFT - 0.14, y, takes.STRING_NAMES[s], fontsize=8, color=GREY)
        for x in (LEFT, RIGHT):
            self.line([x, x], [ys[0], ys[-1]], lw=0.8, color=GREY)
        self.text(LEFT, top - HEAD + 0.06, time_label, fontsize=6.5, color=GREY, ha='left')
        at = {id(n): LEFT + (i + 0.6) * pitch for i, col in enumerate(cols) for n in col}
        white = {'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2}
        for col in cols:
            for n in col:
                x, y = at[id(n)], ys[n['string'] - 1]
                label = 'x' if 'dead' in marks(n) else str(n['fret'])
                self.text(x, y, label, bbox=white, zorder=3, va='center_baseline')
                # A note linked to one on the line above starts its slur or slide at the left edge.
                p = prev.get(id(n))
                from_x = at.get(id(p), LEFT + 0.04) if p is not None else None
                for mark in marks(n):
                    if mark in ('hammer_on', 'pull_off'):
                        x0 = x - 0.17 if from_x is None else from_x
                        rise = min(0.035, 0.015 + 0.07 * (x - x0))
                        self.arc(x0, x, y - 0.08, rise)
                        self.text((x0 + x) / 2, y - 0.12 - rise, mark[0].upper(), fontsize=5)
                    elif mark == 'slide':
                        half = 0.035 if p is None or n['fret'] >= p['fret'] else -0.035
                        x0 = x - 0.2 if from_x is None else max(from_x + 0.07, x - 0.24)
                        self.line([x0, x - 0.07], [y + half, y - half], zorder=4)
                    elif mark == 'bend':
                        path = Curve([(x + 0.06, y), (x + 0.13, y), (x + 0.13, y - 0.1)], [1, 3, 3])
                        self.ax.add_patch(PathPatch(path, fill=False, ec=INK, lw=0.8, zorder=4))
                        head = [(x + 0.13, y - 0.15), (x + 0.105, y - 0.095), (x + 0.155, y - 0.095)]
                        self.ax.add_patch(Polygon(head, closed=True, fc=INK, ec=INK, lw=0.3, zorder=4))
        self.palm_mutes(top - 0.27, cols, at)

    def palm_mutes(self, y, cols, at):
        muted = [any('palm_mute' in marks(n) for n in col) for col in cols]
        i = 0
        while i < len(cols):
            if not muted[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(cols) and muted[j + 1]:
                j += 1
            x0, x1 = at[id(cols[i][0])] - 0.05, at[id(cols[j][0])] + 0.06
            self.text(x0, y, 'P.M.', fontsize=6.5, ha='left')
            if j > i:
                self.line([x0 + 0.26, x1], [y, y], lw=0.6, dashes=(3, 3))
                self.line([x1, x1], [y - 0.04, y + 0.04], lw=0.6)
            i = j + 1


def write(out, notes, title, subtitle=(), per_line=20):
    """Draw `notes` to the PDF `out` (a path or a binary file), `per_line` columns to a line."""
    cols, prev = columns(notes), links(notes)
    pitch = (RIGHT - LEFT) / (per_line + 0.2)
    with PdfPages(out) as pdf:
        page, y = Page(), TOP
        page.text(LEFT - 0.2, y, title, fontsize=12, weight='bold', ha='left')
        for line in (*subtitle, LEGEND):
            y += 0.2
            page.text(LEFT - 0.2, y, line, fontsize=8, color=GREY, ha='left')
        y += 0.25
        for i in range(0, max(len(cols), 1), per_line):
            if y + SYSTEM > PAGE_H - BOTTOM:
                pdf.savefig(page.fig)
                page, y = Page(), TOP
            chunk = cols[i : i + per_line]
            page.system(y + HEAD, chunk, pitch, prev, f'{chunk[0][0]["start"]:.1f} s' if chunk else '')
            y += SYSTEM
        pdf.savefig(page.fig)


def tuning_name(tuning, capo):
    if [t - capo for t in tuning] == STANDARD:
        return 'Standard tuning'
    return 'Tuning ' + ' '.join(PITCH_NAMES[(t - capo) % 12] for t in reversed(tuning))


def write_take(d, out, start=0.0, end=None, source=None):
    """The tab of the take folder `d` between `start` and `end` seconds: the edited tab when one is saved (or
    `source` = 'edited' / 'prediction'). Returns the source drawn."""
    take = takes.load(d)
    source = source or ('edited' if take['edited'] else 'prediction')
    doc = take[source]
    if doc is None:
        raise FileNotFoundError(f'{Path(d).name} has no {source} tab')
    notes = [n for n in doc['notes'] if n['start'] >= start and (end is None or n['start'] < end)]
    tuning = tuning_name(doc['tuning'], doc['capo'])
    if doc['capo']:
        tuning += f', capo {doc["capo"]} (frets counted from the capo)'
    whole = start <= 0 and end is None
    span = 'whole take' if whole else f'{start:g} to {end:g} s' if end is not None else f'from {start:g} s'
    kind = 'corrected tab' if source == 'edited' else 'predicted tab'
    write(out, notes, doc['take_id'], [f'{tuning} · {kind}, {span} · {len(notes)} notes'])
    return source
