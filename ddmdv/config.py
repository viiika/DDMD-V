# Copyright 2026 Jinbin Bai and The MeissonFlow Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Config loading: ``config=<file.yaml>`` plus dotted ``key=value`` overrides from the command line."""

import sys

from omegaconf import OmegaConf


def load_config(argv=None):
    cli = OmegaConf.from_cli(sys.argv[1:] if argv is None else argv)
    if "config" not in cli:
        raise SystemExit("usage: train.py config=<file.yaml> [key=value ...]")
    return OmegaConf.merge(OmegaConf.load(cli.pop("config")), cli)
