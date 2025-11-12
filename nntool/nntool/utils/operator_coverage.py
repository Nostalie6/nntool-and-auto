
import texttable
from nntool.importer.onnx.common.handler_helper import get_opset_status
from nntool.importer.tflite2.common.handler_helper import get_backend_coverage, get_backend_partial_support_detail

def help_onnx():
    ops, counts_by_domain = get_opset_status()
    table = texttable.Texttable()
    table.set_cols_align(['l', 'l', 'l', 'l'])
    table.set_max_width(120)
    table.set_cols_width([15, 20, 15, 60])
    table.add_rows(ops)
    return table, counts_by_domain

def help_tflite():
    ops_dict = get_backend_coverage()[0]
    bc_dict = get_backend_partial_support_detail()

    table = texttable.Texttable()
    table.set_cols_align(['l', 'l', 'l'])
    table.set_max_width(120)
    table.set_cols_width([30, 15, 60])
    for op in ops_dict:
        table.add_row([op, ",".join(str(ver) for ver in ops_dict[op]), bc_dict.get(op, "")])
    return table, ops_dict, bc_dict
