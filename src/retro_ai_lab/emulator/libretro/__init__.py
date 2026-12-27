"""Emulator cores the app runs itself (libretro's, the ones RetroArch uses)."""

from retro_ai_lab.emulator.libretro.adapter import LibretroAdapter
from retro_ai_lab.emulator.libretro.core import LibretroCore

__all__ = ["LibretroAdapter", "LibretroCore"]
