#!/usr/bin/env bash

# Coherent framework revision set validated by the parent ILC repository.
TINYCHAIN_CLIENT_REV="7203cb3d8bc1af90695cba03f95f68e3b4588f50"
TINYCHAIN_SERVER_REV="e400a2cbc75a412a276f7874911071a97dea1877"
TINYCHAIN_IR_REV="9962c09aa61a68ffddc360105eff2943093b0b67"
TINYCHAIN_STATE_REV="e6ee10ea23f7cf44ec148a27d07bf2152abcb772"
TINYCHAIN_VALUE_REV="71faf822b8a84e88b7a2d0ae738169568c05abc1"
TINYCHAIN_WASM_REV="b90d0bd19f0e3e92b011276dbc0185df49785e53"
PATHLINK_REV="73bb99f2af154f2bc8254e029f5fbdd78ff1eaa2"
RJWT_REV="6b5874009184b8e949f8149c644a379c526fc896"

TINYCHAIN_PY_SPEC="tinychain @ git+https://github.com/TinyChain-Inc/client.git@${TINYCHAIN_CLIENT_REV}#subdirectory=py"
RJWT_PY_SPEC="rjwt-py @ git+https://github.com/TinyChain-Inc/rjwt.git@${RJWT_REV}#subdirectory=rjwt-py"
