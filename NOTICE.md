# Attribution

The [repository license](LICENSE) covers Adam Shen’s original work in this distribution.
Earlier versions of some card, game and solver routines carried a separate MIT grant.
Any rights already granted under that license remain intact.

The Leduc rules in [games.py](poker_solver/games.py) were checked against
[OpenSpiel’s Leduc game](https://github.com/google-deepmind/open_spiel/tree/master/open_spiel/games/leduc_poker).
The Python game uses its own implementation. The reference carries the following notice.

> Copyright 2019 DeepMind Technologies Limited
>
> Licensed under the Apache License, Version 2.0 (the "License");
> you may not use this file except in compliance with the License.
> You may obtain a copy of the License at
>
> http://www.apache.org/licenses/LICENSE-2.0
>
> Unless required by applicable law or agreed to in writing, software
> distributed under the License is distributed on an "AS IS" BASIS,
> WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
> See the License for the specific language governing permissions and
> limitations under the License.

NumPy and pytest are installed separately under their own licenses.

## Native engine

The vector DCFR traversal and the fold and showdown evaluation in
[dcfr_vector.rs](native/src/dcfr_vector.rs) and [terminal.rs](native/src/terminal.rs)
adapt the structure of the C++ trainer and evaluator in
[noambrown/poker_solver](https://github.com/noambrown/poker_solver)
(`trainer.cpp`, `trainer.h`, `river_game.h` and `vector_eval`).
The following license applies to the upstream material.

```
MIT License

Copyright (c) 2025 Noam Brown

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Cargo downloads arrayvec, serde, serde_json and their dependencies separately.
Each retains its own license.
