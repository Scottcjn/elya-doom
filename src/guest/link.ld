ENTRY(_start)
MEMORY {
  CODE (rx) : ORIGIN = 0x00001000, LENGTH = 0x000FF000
  RAM  (rw) : ORIGIN = 0x00100000, LENGTH = 0x008E0000
}
SECTIONS {
  .text : { KEEP(*(.text.start)) *(.text .text.*) } > CODE
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .bss (NOLOAD) : { *(.sbss .sbss.* .bss .bss.* COMMON) . = ALIGN(16); _heap_start = .; } > RAM
  _heap_end = 0x009E0000;
  _stack_top = 0x009FFFF0;
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
