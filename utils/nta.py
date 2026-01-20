"""
NTA (Negative Text Augmentation) 
：/ →  → （）

：
-  stage1  NTA；stage2 。
- ，。
"""

import random
from typing import Optional, List, Tuple


class NTAAugmenter:
    """： Hard Negative 。"""

    def __init__(self, num_replace: int = 5):
        self.num_replace = int(num_replace)

        self.color_words = {
            'red': 'blue', 'blue': 'red', 'green': 'yellow', 'yellow': 'green',
            'white': 'black', 'black': 'white', 'gray': 'brown', 'brown': 'gray',
            'orange': 'purple', 'purple': 'orange', 'pink': 'cyan', 'cyan': 'pink',
            'silver': 'gold', 'gold': 'silver', 'grey': 'brown',
        }

        self.direction_words = {
            'left': 'right', 'right': 'left', 'top': 'bottom', 'bottom': 'top',
            'upper': 'lower', 'lower': 'upper', 'north': 'south', 'south': 'north',
            'east': 'west', 'west': 'east', 'front': 'back', 'back': 'front',
            'above': 'below', 'below': 'above', 'near': 'far', 'far': 'near',
            'center': 'corner', 'corner': 'center', 'middle': 'edge', 'edge': 'middle',
        }

        self.antonyms = {
            'big': 'small', 'small': 'big', 'large': 'tiny', 'tiny': 'large',
            'tall': 'short', 'short': 'tall', 'high': 'low', 'low': 'high',
            'wide': 'narrow', 'narrow': 'wide', 'thick': 'thin', 'thin': 'thick',
            'heavy': 'light', 'light': 'heavy', 'old': 'new', 'new': 'old',
            'bright': 'dark', 'dark': 'bright', 'clean': 'dirty', 'dirty': 'clean',
            'full': 'empty', 'empty': 'full', 'open': 'closed', 'closed': 'open',
        }

    def augment(self, text: str, num_replace: Optional[int] = None) -> str:
        num_replace = int(num_replace or self.num_replace)
        words = text.lower().split()

        if len(words) < 3:
            return text

        replacements: List[Tuple[int, str]] = []

        for i, w in enumerate(words):
            if w in self.color_words:
                replacements.append((i, self.color_words[w]))
            elif w in self.direction_words:
                replacements.append((i, self.direction_words[w]))

        if len(replacements) < num_replace:
            used = {i for i, _ in replacements}
            for i, w in enumerate(words):
                if i in used:
                    continue
                if w in self.antonyms:
                    replacements.append((i, self.antonyms[w]))
                    used.add(i)
                    if len(replacements) >= num_replace:
                        break

        if len(replacements) < num_replace:
            used = {i for i, _ in replacements}
            long_idx = [i for i, w in enumerate(words) if len(w) > 3 and i not in used]
            random.shuffle(long_idx)
            for i in long_idx:
                candidates = [w for j, w in enumerate(words) if len(w) > 3 and j != i]
                if not candidates:
                    continue
                replacements.append((i, random.choice(candidates)))
                if len(replacements) >= num_replace:
                    break

        new_words = words.copy()
        for i, new_w in replacements[:num_replace]:
            new_words[i] = new_w

        return ' '.join(new_words)
