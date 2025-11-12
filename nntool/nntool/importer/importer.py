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

import re
import typing
import glob
from importlib import import_module
from typing import Any, Mapping
#pylint: disable=no-name-in-module
from onnx import ModelProto as OnnxModelProto
from onnx import load as onnx_load

if typing.TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph

def expand_filename(filename):
    paths = glob.glob(filename)
    if not paths:
        raise FileNotFoundError(f'{filename} not found')
    if len(paths) > 1:
        raise ValueError(f'more than one file matches {filename} {paths}')
    return paths[0]

def load_onnx(model_or_filename):
    if isinstance(model_or_filename, OnnxModelProto):
        return model_or_filename
    if isinstance(model_or_filename, str):
        return onnx_load(expand_filename(model_or_filename.strip()))
    return None

def load_tflite(model_or_filename):
    if isinstance(model_or_filename, bytes) and len(model_or_filename) > 7 and model_or_filename[4:8] == b"TFL3":
        return model_or_filename
    if isinstance(model_or_filename, str):
        return open(model_or_filename.strip(), "rb").read()
    return None

GRAPH_IMPORTERS = {
    'onnx': {
        'importer_class': 'OnnxImporter',
        'path': 'nntool.importer.onnx.onnx',
        'loader': load_onnx,
        'match': r".*\.onnx$"
    },
    'tflite': {
        'importer_class': 'TFLiteImporter',
        'path': 'nntool.importer.tflite2.tflite',
        'loader': load_tflite,
        'match': r".*\.tflite$"
    },
}


class ImportException(Exception):
    pass


def match_importer(filename):
    for _, v in GRAPH_IMPORTERS.items():
        for match in v['matches']:
            if re.search(match, filename):
                return v
    return None


def requires_tensor_file(filename: str) -> bool:
    importer = match_importer(filename)
    if importer is None:
        raise ValueError()
    return importer['loader'] is not None


def create_graph(filename_or_model: Any, graph_format: str = "unknown", opts: Mapping = None) -> 'NNGraph':
    if opts is None:
        opts = {}
    model = None
    if graph_format != "unknown":
        graph_format = graph_format.lower()
        if graph_format not in GRAPH_IMPORTERS:
            raise ValueError("Unknown format")
        model = GRAPH_IMPORTERS[graph_format]['loader'](filename_or_model)
        filename = filename_or_model if isinstance(filename_or_model, str) else f'{graph_format}_model'
    elif isinstance(filename_or_model, str):
        filename_or_model = filename_or_model.strip()
        graph_format = next(iter(
            gf for gf in GRAPH_IMPORTERS
            if re.search(GRAPH_IMPORTERS[gf]['match'], filename_or_model, re.IGNORECASE)), None)
        if graph_format is not None:
            model = GRAPH_IMPORTERS[graph_format]['loader'](filename_or_model)
        filename = filename_or_model
    else:
        loads = [(gf, imp['loader'](filename_or_model)) for gf, imp in GRAPH_IMPORTERS.items()]
        graph_format, model = next(iter((gf, mod) for gf, mod in loads if mod), (None, None))
        filename = f'{graph_format}_model'

    if model is None or graph_format is None:
        raise ImportException(f"Unable to load {filename} in {graph_format} format")
    importer = GRAPH_IMPORTERS[graph_format]
    importer = getattr(import_module(
        importer['path']), importer['importer_class'])

    graph = importer().create_graph(model, filename, opts)
    return graph
