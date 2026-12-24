#!/bin/bash
# Build Doom as a bare-metal RISC-V ELF: build/doom.elf
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
dg=$root/third_party/doomgeneric-src/doomgeneric
out=$root/build/guest
mkdir -p "$out"

F="--target=riscv32-unknown-none-elf -march=rv32im_zba_zbb_zbs -mabi=ilp32 -mno-relax -mno-strict-align
   -ffreestanding -nostdlibinc -fno-pic -fno-common -fwrapv -fno-strict-aliasing -fno-math-errno
   -std=gnu11 -w -O2 -I$here/include -I$here -I$dg
   -DNORMALUNIX -DLINUX -D_DEFAULT_SOURCE -DDOOMGENERIC_RESX=1 -DDOOMGENERIC_RESY=1 -ffile-prefix-map=$(cd "$here/../.." && pwd)/="

SRC="dummy am_map doomdef doomstat dstrings d_event d_items d_iwad d_loop d_main d_mode d_net f_finale f_wipe
 g_game hu_lib hu_stuff info i_cdmus i_endoom i_joystick i_scale i_sound i_system i_timer memio m_argv m_bbox
 m_cheat m_config m_controls m_menu m_misc m_random p_ceilng p_doors p_enemy p_floor p_inter p_lights
 p_map p_maputl p_mobj p_plats p_pspr p_saveg p_setup p_sight p_spec p_switch p_telept p_tick p_user r_bsp r_data
 r_draw r_main r_plane r_segs r_sky r_things sha1 sounds statdump st_lib st_stuff s_sound tables v_video wi_stuff
 w_checksum w_main w_wad z_zone i_input doomgeneric"

objs=()
for s in $SRC; do
  extra=""
  # The two hot loops live in platform.c; keep id's versions under another name.
  [ "$s" = r_draw ] && extra="-DR_DrawColumn=R_DrawColumn_id -DR_DrawSpan=R_DrawSpan_id"
  # So does sound.
  [ "$s" = i_sound ] && extra=$(for f in GetSfxLumpNum StartSound StopSound SoundIsPlaying UpdateSoundParams RegisterSong UnRegisterSong PlaySong StopSong; do echo "-DI_$f=I_${f}_id"; done)
  clang $F $extra -flto=full -c "$dg/$s.c" -o "$out/$s.o" &
  objs+=("$out/$s.o")
done
clang $F -flto=full -c "$here/platform.c" -o "$out/platform.o" &
clang $F -flto=full -c "$here/mind.c" -o "$out/report.o" &
clang $F -fno-builtin -c "$here/libc.c" -o "$out/libc.o" &
wait
ld.lld -T "$here/link.ld" --gc-sections --emit-relocs --lto-O2 \
  "${objs[@]}" "$out/platform.o" "$out/report.o" "$out/libc.o" -o "$root/build/doom.elf" -Map="$root/build/doom.map"
llvm-size-20 "$root/build/doom.elf" 2>/dev/null || size "$root/build/doom.elf" || true
