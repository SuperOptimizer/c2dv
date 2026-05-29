# Embed a .metal source file as a C string literal header for runtime compile.
# Invoked with -DSRC=<file.metal> -DOUT=<header.h>.

file(READ ${SRC} content)
# Escape backslashes and quotes, then wrap each line as a C string literal.
string(REPLACE "\\" "\\\\" content "${content}")
string(REPLACE "\"" "\\\"" content "${content}")
string(REPLACE "\n" "\\n\"\n\"" content "${content}")

file(WRITE  ${OUT} "/* Auto-generated from c2dv_decode.metal. Do not edit. */\n")
file(APPEND ${OUT} "#ifndef C2DV_METAL_SRC_H\n#define C2DV_METAL_SRC_H\n")
file(APPEND ${OUT} "static const char *c2dv_metal_src =\n\"${content}\";\n")
file(APPEND ${OUT} "#endif\n")
