# Copyright (C) 2023  GreenWaves Technologies, SAS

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

import json
from dataclasses import dataclass, field
from operator import attrgetter
from typing import (TYPE_CHECKING, Any, Iterator, Mapping, MutableMapping,
                    MutableSequence, Union, Sequence)

from dataclasses_json import DataClassJsonMixin

from nntool.graph.types.base import NNNodeBase
from nntool.generation.code_block import CodeBlock

if TYPE_CHECKING:
    from nntool.graph.nngraph import NNGraph



@dataclass
class VFSVolume(DataClassJsonMixin):
    name: str
    partitions: MutableSequence[str] = field(default_factory=list)
    bootable: bool = False


@dataclass
class VFSSection(DataClassJsonMixin):
    name: str
    template: str
    properties: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def fsbl() -> "VFSSection":
        return VFSSection(
            name="fsbl",
            template="rom",
            properties={
                "binary": None,
                "boot": True,
                "subtype": "fsbl"
            })

    @staticmethod
    def meta_table(name="meta_table", **properties) -> "VFSSection":
        return VFSSection(
            name=name,
            template="meta table",
            properties=properties)

    @staticmethod
    def ssbl() -> "VFSSection":
        return VFSSection(
            name="ssbl",
            template="app binary",
            properties={
                "binary": None,
                "compressed": True,
                "subtype": "ssbl"})

    @staticmethod
    def partition_table(name="partition table") -> "VFSSection":
        return VFSSection(
            name=name,
            template="partition table v2")

    @staticmethod
    def volume_table(name="volume_table", volumes: MutableSequence[VFSVolume] = None) -> "VFSSection":
        if volumes is None:
            volumes = []
        return VFSSection(
            name=name,
            template="volume table",
            properties={
                "volumes": volumes
            })

    @staticmethod
    def app(name="app") -> "VFSSection":
        return VFSSection(
            name=name,
            template="app binary",
            properties={
                "binary": None,
                "compressed": False
            })

    @staticmethod
    def boot_app(name="app") -> "VFSSection":
        return VFSSection(
            name=name,
            template="rom",
            properties={
                "binary": None,
                "boot": True
            })

    @staticmethod
    def readfs(name) -> "VFSSection":
        return VFSSection(
            name=name,
            template="readfs",
            properties={
                "files": []
            })

@dataclass
class VFSDevice(DataClassJsonMixin):
    name: str
    sections: MutableSequence[VFSSection] = field(default_factory=list)


@dataclass
class VFSLayout(DataClassJsonMixin):
    flashes: MutableSequence[VFSDevice] = field(default_factory=list)



@dataclass
class MemoryArea:
    """ Describes a memory area that the autotiler will use.

        Args:
            name (int): The name of the memory area.
            level (int): The level of the memory area. Limited to 1-3.
            size (int): The size in bytes of the memory area.
            device_type (str): device type of the memory area.
                One of: ram, vfs, hyperflash, ospiflash, qspiflash, hyperram, ospiram
            flash (str): Gives the physical device name (flashes) in the flash layout definition
                in the GAP SDK (see SDK_ROOT/utils/layouts). Only used when device_type is vfs. If
                the default layouts are in use this will generally be flash or mram
            volume (str): Gives the volume name in the flash layout definition
                in the GAP SDK (see SDK_ROOT/utils/layouts). Only used when device_type is vfs. If
                the default layouts are in use this will generally be app
            partition (str): Gives the partition name in the flash layout definition
                in the GAP SDK (see SDK_ROOT/utils/layouts). Only used when device_type is vfs. If
                the default layouts are in use this will generally be readfs
            filename (str): Gives the filename of the file containing the tensors. Only specified in device_type
                is vfs, hyperflash, ospiflash or qspiflash
            externally_managed (bool): Memory area will not be initialised in generated graph constructor and must be
                initialised manually by programmer
            input_home (bool): Home location for input tensors. Input tensors will be allocated in this memory area
                before graph execution
            input_exec (bool): Exec location for input tensors. Input tensors will be allocated in this memory area
                before during graph execution. If left undefined the autotile may promote the tensor to an area
                closer to the first memory area.
            output_home (bool): Home location for output tensors. Output tensors will be allocated in this memory area
                before graph execution
            output_exec (bool): Exec location for output tensors. Output tensors will be allocated in this memory area
                before during graph execution. If left undefined the autotile may promote the tensor to an area
                closer to the first memory area.
            const_home (bool): Home location for cost tensors. Constant tensors will be allocated in this memory area
                before graph execution
            const_priority (bool): Priority home location for cost tensors. Constant tensors will be promoted into this memory area
                for allocation before graph execution if they fit
            const_exec (bool): Exec location for cost tensors. Constant tensors will be allocated in this memory area
                before during graph execution. If left undefined the autotile may promote the tensor to an area
                closer to the first memory area.  
            vfs_priority (int): If memory area device_type vfs which priority is it          

    """
    name: str
    level: int
    size: int = None
    device_type: str = "ram"
    volume: str = ""
    flash: str = ""
    partition: str = ""
    filename: str = ""
    externally_managed: bool = False
    input_home: bool = False
    input_exec: bool = False
    output_home: bool = False
    output_exec: bool = False
    const_priority: bool = False
    const_home: bool = False
    const_exec: bool = False
    app_home: bool = False
    vfs_priority: int = 1
    prefix:str = ""

    FLASH_DEVICE_TYPES = ["vfs", "hyperflash", "emram",
                          "ospiflash", "qspiflash", "defaultflash"]
    RAM_DEVICE_TYPES = ["ram", "hyperram", "qspiram", "ospiram", "defaultram"]
    DEVICE_TYPE_VALID_LEVELS = {
        "ram": {1, 2},
        "defaultram": {3},
        "hyperram": {3},
        "qspiram": {3},
        "ospiram": {3},
        "vfs": {3},
        "defaultflash": {3},
        "emram": {3},
        "hyperflash": {3},
        "ospiflash": {3},
        "qspiflash": {3}
    }

    DEVICE_TYPE_TO_AT_TYPE = {
        "hyperram": "AT_MEM_L3_HRAM",
        "qspiram": "AT_MEM_L3_QSPIRAM",
        "ospiram": "AT_MEM_L3_OSPIRAM",
        "defaultram": "AT_MEM_L3_DEFAULTRAM",
        "hyperflash": "AT_MEM_L3_HFLASH",
        "qspiflash": "AT_MEM_L3_QSPIFLASH",
        "ospiflash": "AT_MEM_L3_OSPIFLASH",
        "emram": "AT_MEM_L3_MRAMFLASH",
        "vfs": "AT_MEM_L3_PRI{}",
        "defaultflash": "AT_MEM_L3_DEFAULTFLASH",
        "ram": "AT_MEM_L{}"
    }

    @staticmethod
    def L1Memory(name: str, size: int, prefix="") -> "MemoryArea":
        """ Initialise L1 Memory area

        Args:
            name (str): Name of area
            size (int): Size of area

        Returns:
            MemoryArea: Initialized memory area
        """
        return MemoryArea(name, 1, size=size, prefix=prefix)

    @staticmethod
    def L2Memory(name: str, size: int, externally_managed=False, prefix="") -> "MemoryArea":
        """ Initialise L2 Memory area

        Args:
            name (str): Name of area
            size (int): Size of area
            externally_managed (bool): Memory area is not initialised by graph constructor if True
            prefix (str): Prefix added during generation. Normally the graph name

        Returns:
            MemoryArea: Initialized memory area
        """
        return MemoryArea(name, 2, size=size, externally_managed=externally_managed, prefix=prefix)

    @staticmethod
    def L3RAM(name: str, size: int, device_type: str = "ospiram",
              input_home=False, output_home=False,
              externally_managed=False, prefix="") -> "MemoryArea":
        """ Initialise L3 RAM Memory area

        Args:
            name (str): Name of area
            size (int): Size of area
            device_type (str, optional): Autotiler device type. Defaults to "ospiram".
            input_home (bool, optional): Set as default home location for inputs. Defaults to False.
            output_home (bool, optional): Set as default home location for outputs. Defaults to False.
            externally_managed (bool): Memory area is not initialised by graph constructor if True
            prefix (str): Prefix added during generation. Normally the graph name

        Returns:
            MemoryArea: Initialized memory area
        """
        return MemoryArea(name, 3, size=size, device_type=device_type,
                          input_home=input_home, output_home=output_home,
                          externally_managed=externally_managed, prefix=prefix)

    @staticmethod
    def L3VFSFlash(name: str, size: int,
                   flash: str = "flash",
                   volume: str = "app",
                   partition: str = "readfs_flash",
                   filename: str = "",
                   const_home=True,
                   app_home=False,
                   priority: int = 1,
                   externally_managed=False,
                   prefix="") -> "MemoryArea":
        """ Initialise L3 VFS with device name "flash"

        Args:
            name (str): Name of area
            size (int): Size of area
            flash (str, optional): VFS layout flash name. Defaults to "flash".
            volume (str, optional): VFS layout volume name. Defaults to "app".
            partition (str, optional): VFS layout partition name. Defaults to "readfs_flash".
            filename (str, optional): filename for contents. Defaults to "".
            const_home (bool, optional): are constants homed here by default. Defaults to True.
            app_home (bool, optional): is application placed here. Defaults to False.
            externally_managed (bool): If false autotiler will manage opening and closing the device.
            prefix (str): Prefix added during generation. Normally the graph name

        Returns:
            MemoryArea: Initialized memory area
        """
        if not filename:
            filename = f"L3_Flash_Const.dat"
        return MemoryArea(name, 3, size=size, device_type="vfs", filename=filename,
                          flash=flash, partition=partition, volume=volume, const_home=const_home, app_home=app_home,
                          vfs_priority=priority, prefix=prefix, externally_managed=externally_managed)

    @staticmethod
    def L3VFSMRAM(name: str, size: int,
                  flash: str = "mram",
                  volume: str = "app",
                  partition: str = "readfs_mram",
                  app_home=True,
                  const_home=True,
                  const_priority=False,
                  externally_managed=False,
                  filename: str = "", priority: int = 1, prefix="") -> "MemoryArea":
        if not filename:
            filename = f"L3_Flash_Const.dat"
        return MemoryArea(name, 3, size=size, device_type="vfs", filename=filename,
                          flash=flash, partition=partition, volume=volume, const_home=const_home, prefix=prefix,
                          externally_managed=externally_managed, const_priority=const_priority, app_home=app_home)

    @property
    def is_flash(self):
        return self.device_type in self.FLASH_DEVICE_TYPES

    @property
    def is_ram(self):
        return self.device_type in self.RAM_DEVICE_TYPES

    @property
    def at_mem_location(self):
        if self.device_type == "ram":
            return self.DEVICE_TYPE_TO_AT_TYPE["ram"].format(self.level)
        if self.device_type == "vfs":
            return self.DEVICE_TYPE_TO_AT_TYPE["vfs"].format(self.vfs_priority)
        return self.DEVICE_TYPE_TO_AT_TYPE[self.device_type]

    @property
    def at_devcfg_varname(self):
        return f'{self.prefix}{self.name}_devcfg'

    @property
    def at_memory_device(self):
        params = ",".join([
            self.at_mem_location,
            str(self.size),
            '"0"' if self.is_flash else f'"{self.prefix}L{self.level}_Memory"',
            f'"{self.prefix}{self.filename}"' if self.is_flash else '0',
            'AT_MEMORYDEVICE_FLAGS_EXT_MANAGED' if self.externally_managed else '0',
            f'"{self.at_devcfg_varname}"' if self.device_type == "vfs" else '0'])
        return f'MemoryDevice({params})'

    @property
    def at_devcfg(self):
        if self.device_type == "vfs":
            return f'void * {self.at_devcfg_varname} = "/{self.volume}/{self.partition}";'
        return ""

    def __post_init__(self):
        if self.level < 1 or self.level > 3:
            raise ValueError(f'Invalid level {self.level}. Must be from 1-3.')

        if self.prefix and not self.prefix.endswith('_'):
            self.prefix += "_"

        if self.device_type:
            self.device_type = self.device_type.lower()
        elif self.level in [1, 2]:
            self.device_type = "ram"
        else:
            self.device_type = "vfs"

        valid_levels = self.DEVICE_TYPE_VALID_LEVELS.get(self.device_type)
        if valid_levels is None:
            raise ValueError(f"unknown device type {self.device_type}")

        if self.level not in valid_levels:
            raise ValueError(f'device type {self.device_type} cannot be defined '
                             f'at level {self.level} only level(s) {valid_levels}')

        if self.device_type == "vfs":
            if not self.volume:
                raise ValueError('vfs selected but no volume given')
            if not self.flash:
                raise ValueError('vfs selected but no device name given')
            if not self.partition:
                raise ValueError('vfs selected but no partition name given')

        if self.is_flash and not self.filename:
            self.filename = "L3_Flash_Const.dat"

        if not self.size or self.size < 0:
            raise ValueError('negative or missing size')



@dataclass
class NodeMemorySettings:
    """ Settings for memory allocation overrides for constant, input or output nodes

    Args:
        home (str): Home location area name
        execute (str): Exec location area name
    """
    home: str = None
    execute: str = None



@dataclass
class MemoryConfiguration:
    """ Memory area configuration
    Args:
        areas (MutableSequence[MemoryArea]): Areas of memory used by the autotiler in order of priority
        nodes (MutableMapping[str, NodeMemorySettings]): Overrides for Constant, Input and Output nodes
            controlling home and execution locations.
        use_ssbl (bool): Create layout with SSBL
        custom_layout (VFSLayout): Custom VFS layout for flash
        l2_static_budget (int): Portion of l2 memory area to use for constants (-1 means use as much as possible)
    """
    areas: MutableSequence[MemoryArea] = field(default_factory=list)
    nodes: MutableMapping[str, NodeMemorySettings] = field(
        default_factory=dict)
    use_ssbl: bool = False
    custom_layout: VFSLayout = None
    l2_static_budget: int = -1

    @staticmethod
    def default_with_l3_flash(
            l1_size: int,
            l2_size: int,
            l3_flash_size: int = 64000000,
            prefix="") -> "MemoryConfiguration":
        """ Default configuration with flash only

        Args:
            l1_size (int): Size of L1
            l2_size (int): Size of L2
            l3_flash_size (int, optional): Size of flash. Defaults to 64000000.
            use_ssbl (bool, optional): Use SSBL flash layout. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """
        return MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", l1_size, prefix=prefix),
                MemoryArea.L2Memory("l2", l2_size, prefix=prefix),
                MemoryArea.L3VFSFlash("l3Pri1", l3_flash_size, app_home=True, const_home=True, prefix=prefix)
            ]
        )

    @staticmethod
    def default_with_l3_ram_and_flash(
            l1_size: int,
            l2_size: int,
            l3_ram_size=8000000,
            l3_ram_device_type="ospiram",
            l3_flash_size=64000000,
            prefix="") -> "MemoryConfiguration":
        """ Default configuration with flash and external l3 ram only

        Args:
            l1_size (int): Size of L1
            l2_size (int): Size of L2
            l3_ram_size (int, optional): L3 RAM size. Defaults to 8000000.
            l3_ram_device_type (str, optional): L3 RAM device. Defaults to "ospiram".
            l3_flash_size (int, optional): Size of flash. Defaults to 64000000.
            use_ssbl (bool, optional): Use SSBL flash layout. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """
        return MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", l1_size, prefix=prefix),
                MemoryArea.L2Memory("l2", l2_size, prefix=prefix),
                MemoryArea.L3RAM("l3ram", l3_ram_size,
                                 device_type=l3_ram_device_type, prefix=prefix),
                MemoryArea.L3VFSFlash("l3Pri1", l3_flash_size, prefix=prefix, const_home=True, app_home=True)
            ]
        )

    @staticmethod
    def default_with_l3_emram(
            l1_size: int,
            l2_size: int,
            l3_mram_size=2000000,
            use_ssbl=False,
            prefix="") -> "MemoryConfiguration":
        """ Default configuration with flash and external l3 eMRAM only

        Args:
            l1_size (int): Size of L1
            l2_size (int): Size of L2
            l3_mram_size (int, optional): eMRAM size. Defaults to 2000000.
            use_ssbl (bool, optional): Use SSBL flash layout. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """

        return MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", l1_size, prefix=prefix),
                MemoryArea.L2Memory("l2", l2_size, prefix=prefix),
                MemoryArea.L3VFSMRAM("l3Pri1", l3_mram_size, const_priority=False, const_home=True, prefix=prefix)
            ],
            use_ssbl=use_ssbl
        )

    @staticmethod
    def default_with_l3_ram_and_emram(
            l1_size: int,
            l2_size: int,
            l3_ram_size: int = 8000000,
            l3_ram_device_type="ospiram",
            l3_mram_size=2000000,
            use_ssbl=False,
            prefix="") -> "MemoryConfiguration":
        """_summary_

        Args:
            l1_size (int): Size of L1
            l2_size (int): Size of L2
            l3_ram_size (int, optional): L3 RAM size. Defaults to 8000000.
            l3_ram_device_type (str, optional): L3 RAM device. Defaults to "ospiram".
            l3_mram_size (int, optional): _description_. Defaults to 2000000.
            use_ssbl (bool, optional): Use SSBL flash layout. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """
        return MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", l1_size, prefix=prefix),
                MemoryArea.L2Memory("l2", l2_size, prefix=prefix),
                MemoryArea.L3RAM("l3ram", l3_ram_size,
                                 device_type=l3_ram_device_type, prefix=prefix),
                MemoryArea.L3VFSMRAM("l3Pri1", l3_mram_size, const_priority=False, const_home=True, prefix=prefix)
            ],
            use_ssbl=use_ssbl
        )

    @staticmethod
    def default_with_l3_pri_emram_and_flash(
            l1_size: int,
            l2_size: int,
            l3_mram_size=2000000,
            l3_flash_size=64000000,
            use_ssbl=False,
            prefix="") -> "MemoryConfiguration":
        """_summary_

        Args:
            l1_size (int): Size of L1
            l2_size (int): Size of L2
            l3_mram_size (int, optional): _description_. Defaults to 2000000.
            l3_flash_size (int, optional): _description_. Defaults to 64000000.
            use_ssbl (bool, optional): Use SSBL flash layout. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """
        return MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", l1_size, prefix=prefix),
                MemoryArea.L2Memory("l2", l2_size, prefix=prefix),
                MemoryArea.L3VFSMRAM("l3_mram", l3_mram_size, const_home=False, const_priority=True, app_home=True, prefix=prefix, priority=1),
                MemoryArea.L3VFSFlash("l3_flash", l3_flash_size, const_home=True, prefix=prefix, priority=2)
            ],
            use_ssbl=use_ssbl
        )

    @staticmethod
    def default_gapmod_gap9(
            l1_size=128000,
            l2_size=1300000,
            l3_ram_size: int = 8000000,
            l3_ram_device_type="ospiram",
            l3_mram_size=1300000,
            l3_flash_size=64000000,
            use_ssbl=False,
            app_in_flash=False,
            const_in_flash=True,
            use_priviledged=False,
            prefix="") -> "MemoryConfiguration":
        """_summary_

        Args:
            l1_size (int): Size of L1
            l2_size (int): Size of L2
            l3_ram_size (int, optional): L3 RAM size. Defaults to 8000000.
            l3_ram_device_type (str, optional): L3 RAM device. Defaults to "ospiram".
            l3_mram_size (int, optional): _description_. Defaults to 2000000.
            l3_flash_size (int, optional): _description_. Defaults to 64000000.
            use_ssbl (bool, optional): Use SSBL flash layout. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """
        if not const_in_flash and use_priviledged:
            raise ValueError("If using priledged constants home must be flash")
        if use_ssbl and app_in_flash:
            raise ValueError("SSBL requires app in mram")

        mram_priority = 1 if use_priviledged or not const_in_flash else None
        flash_priority = (2 if use_priviledged else 1) if const_in_flash else None
        return MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", l1_size, prefix=prefix),
                MemoryArea.L2Memory("l2", l2_size, prefix=prefix),
                MemoryArea.L3RAM("l3ram", l3_ram_size,
                                 device_type=l3_ram_device_type, prefix=prefix),
                MemoryArea.L3VFSMRAM("l3_mram", l3_mram_size, const_home=not const_in_flash,
                                     app_home=not app_in_flash, const_priority=use_priviledged,
                                     prefix=prefix, priority=mram_priority),
                MemoryArea.L3VFSFlash("l3_flash", l3_flash_size, const_home=const_in_flash, app_home=app_in_flash,
                                      prefix=prefix,priority=flash_priority)
            ],
            use_ssbl=use_ssbl
        )

    def __post_init__(self):
        if len(self.areas) < 2 or len(self.areas) > 5:
            raise ValueError(
                'memory configuration must have at least 2 levels and no more than 5')
        if self.areas[0].level != 1:
            raise ValueError(
                'top priority memory area must be level 1 not {self.areas[0].level}')
        if self.areas[1].level != 2:
            raise ValueError(
                'second priority memory area must be level 2 not {self.areas[1].level}')
        count_l1l2 = 0
        count_ram = 0
        count_flash = 0
        device_types_seen = set()
        for area in self.areas:
            if area.level <= 2:
                count_l1l2 += 1
            elif area.is_flash:
                count_flash += 1
            elif area.is_ram:
                count_ram += 1
            if area.device_type in device_types_seen and area.device_type not in ["vfs", "ram"]:
                raise ValueError(
                    f'{area.device_type} cannot be defined more than once')
            device_types_seen.add(area.device_type)

        if count_l1l2 > 2:
            raise ValueError("Only 1 L1 and 1 L2 area can be defined")
        if count_ram > 1:
            raise ValueError("Only 1 L3 RAM area can be defined")
        if count_flash > 2:
            raise ValueError("Only 2 L3 flash areas can be defined")

    def get_vfs_flash_area(self, type_name: str) -> MemoryArea:
        """ Get a VFS flash area by flash name

        Args:
            type_name (str): Flash type name

        Returns:
            MemoryArea: Memory area or None if not found
        """
        for area in self.areas:
            if area.level == 3 and area.device_type == "vfs" and area.flash == type_name:
                return area
        return None

    @property
    def has_l3_ram(self) -> bool:
        for area in self.areas:
            if area.level == 3 and area.is_ram:
                return True
        return False

    def has_vfs_flash_type(self, type_name: str) -> bool:
        for area in self.areas:
            if area.level == 3 and area.device_type == "vfs" and area.flash == type_name:
                return True
        return False

    @property
    def has_vfs_flash(self) -> bool:
        """ Check if VFS flash area with flash name flash exists

        Returns:
            bool: Boolean result
        """
        return self.has_vfs_flash_type("flash")

    @property
    def has_vfs_mram(self) -> bool:
        """ Check if VFS flash area with flash name mram exists

        Returns:
            bool: Boolean result
        """
        return self.has_vfs_flash_type("mram")

    def get_area(self, name: str) -> MemoryArea:
        """ Get memory area by area name

        Args:
            name (str): Name to search for

        Returns:
            MemoryArea: Memory area or None if not found
        """
        for area in self.areas:
            if area.name == name:
                return area
        return None

    def set_node(self, node_or_name: Union[str, NNNodeBase], home: str = "", execute: str = "") -> "MemoryConfiguration":
        """ Set node output home and exec locations

        Args:
            node_or_name (Union[str, NNNodeBase]): Name of the node or the node
            home (str, optional): Home execution location memory area name. Defaults to "".
            execute (str, optional): Exec execution location memory area name. Defaults to "".

        Raises:
            ValueError: Area name not found in configuration

        Returns:
            MemoryConfiguration: returns self
        """
        if isinstance(node_or_name, NNNodeBase):
            node_or_name = node_or_name.name
        for area_name in [home, execute]:
            if area_name and not self.get_area(area_name):
                raise ValueError(f'area {area_name} not found')
        self.nodes[node_or_name] = NodeMemorySettings(
            home=home, execute=execute)
        return self

    def set_execute_constants_from_flash(self) -> "MemoryConfiguration":
        """ Sets execute all constants from flash

        Raises:
            ValueError: Flash configuration not understood

        Returns:
            MemoryConfiguration: returns self
        """
        if self.areas[-1].device_type not in MemoryArea.FLASH_DEVICE_TYPES:
            raise ValueError(
                "Single flash constant area not found last in memory areas")
        self.areas[-1].const_exec = self.areas[2].const_home = True
        return self

    def set_execute_constant_from_flash(self, node_or_name: Union[str, NNNodeBase]) -> "MemoryConfiguration":
        """ Set execute single constant from flash

        Args:
            node_or_name (Union[str, NNNodeBase]): Name of the node or the node

        Raises:
            ValueError: Area name not found in configuration

        Returns:
            MemoryConfiguration: returns self
        """
        if self.areas[-1].device_type not in MemoryArea.FLASH_DEVICE_TYPES:
            raise ValueError(
                "Single flash constant area not found last in memory areas")
        if isinstance(node_or_name, NNNodeBase):
            node_or_name = node_or_name.name
        self.set_node(
            node_or_name, home=self.areas[-1].name, execute=self.areas[-1].name)
        return self

    def set_sizes(self, **kwargs) -> "MemoryConfiguration":
        """ Set sizes of a series of memory areas

        Raises:
            ValueError: Memory area name not found

        Returns:
            MemoryConfiguration: returns self
        """
        for k, v in kwargs.items():
            area = self.get_area(k)
            if not area:
                raise ValueError(f'area {k} not found')
            area.size = v
        return self

    def get_all_flash_devices(self) -> Iterator[MemoryArea]:
        return filter(lambda x: x.is_flash, self.areas)

    def get_priviledged_flash(self) -> MemoryArea:
        flashes = sorted(self.get_all_flash_devices(), key=attrgetter("vfs_priority"))
        if len(flashes) > 1 and flashes[0].const_priority:
            return flashes[0]
        return None

    def get_flash(self) -> MemoryArea:
        flashes = sorted(self.get_all_flash_devices(), key=attrgetter("vfs_priority"))
        if flashes:
            return flashes[-1]
        return None

    def _get_layout_no_ssbl(self):
        layout = VFSLayout()
        lfs_volumes = []
        flash_area = self.get_vfs_flash_area("flash")
        if flash_area:
            flash = VFSDevice(name="flash")
            flash.sections.append(VFSSection.readfs(flash_area.partition))
            lfs_volumes.append(flash_area.partition)
            layout.flashes.append(flash)

        mram_area = self.get_vfs_flash_area("mram")
        if mram_area:
            lfs_volumes.append(mram_area.partition)

        mram = VFSDevice(
            name="mram",
            sections=[
                VFSSection.boot_app(),
                VFSSection.meta_table(
                    "meta_table",
                    pt_a="partition_table"
                ),
                VFSSection.partition_table("partition_table"),
                VFSSection.volume_table("volume_table", [
                    VFSVolume("app", ["app"] + lfs_volumes, bootable=True),
                    VFSVolume("factory", ["partition_table",
                              "volume_table", "meta_table"])
                ])
            ])
        layout.flashes.append(mram)

        if mram_area:
            mram.sections.append(VFSSection.readfs(mram_area.partition))
        return json.dumps(layout.to_dict(), indent=2)

    def _get_layout_ssbl(self):
        layout = VFSLayout()
        lfs_volumes = []
        flash_area = self.get_vfs_flash_area("flash")
        if flash_area:
            flash = VFSDevice(name="flash")
            flash.sections.append(VFSSection.readfs(flash_area.partition))
            lfs_volumes.append(flash_area.partition)
            layout.flashes.append(flash)

        mram_area = self.get_vfs_flash_area("mram")
        if mram_area:
            lfs_volumes.append(mram_area.partition)

        mram = VFSDevice(
            name="mram",
            sections=[
                VFSSection.fsbl(),
                VFSSection.meta_table(
                    "meta_table",
                    ssbl_a="ssbl",
                    pt_a="partition_table"
                ),
                VFSSection.ssbl(),
                VFSSection.partition_table("partition_table"),
                VFSSection.volume_table("volume_table", [
                    VFSVolume("app", ["app"] + lfs_volumes, bootable=True),
                    VFSVolume("factory", ["partition_table",
                              "volume_table", "meta_table"])
                ]),
                VFSSection.app("app")
            ])
        layout.flashes.append(mram)

        if mram_area:
            mram.sections.append(VFSSection.readfs(mram_area.partition))
        return json.dumps(layout.to_dict(), indent=2)

    def get_layout(self) -> str:
        """ Get GAPY json layout description

        Returns:
            str: GAPY json layout description
        """
        if self.custom_layout:
            return self.custom_layout
        if self.use_ssbl:
            return self._get_layout_ssbl()
        return self._get_layout_no_ssbl()

    @staticmethod
    def write_config_var(codeblock: CodeBlock, name: str, var_type: str, var_prompt: str,
                         var_default: Union[str, int], help_string: Sequence[str]):
        """ write a config variable

        :meta private:
        """
        codeblock.write(f'config {name}')
        codeblock.indent()
        codeblock.write(f'{var_type} "{var_prompt}"')
        if isinstance(var_default, str):
            codeblock.write(f'default "{var_default}"')
        else:
            codeblock.write(f'default {var_default}')
        codeblock.write('help')
        codeblock.indent()
        for line in help_string:
            codeblock.write(line)
        codeblock.deindent()
        codeblock.deindent()
        codeblock.nl()

    def get_memory_devcfg(self, cb: CodeBlock=None):
        """ Get AT model memory control structure initialisation

        :meta private:
        """
        if not cb:
            cb = CodeBlock()
        for area in self.areas:
            init = area.at_devcfg
            if init:
                cb.write(init)
        return cb

    def get_memory_devices(self, cb: CodeBlock=None):
        """ Get AT model memory devices

        :meta private:
        """
        if not cb:
            cb = CodeBlock()
        cb.write('SetMemoryDevices(')
        cb.indent()
        cb.write(f"{len(self.areas)}")
        for area in self.areas:
            if area.is_flash and not (area.const_home or area.const_priority or area.const_exec):
                continue
            cb.append(',')
            cb.write(area.at_memory_device)
        cb.deindent()
        cb.write(');')
        return cb

    def get_autotiler_add_model(self, target_name, model_path, expr_path, tensors_path, flash_layout):
        params = [
            f"  TARGET_NAME {target_name}",
            f"  MODEL_PATH {model_path}",
            f"  MODEL_TENSORS_DIR {tensors_path}",
        ]
        priority = 0
        for area in self.areas:
            if not area.is_flash or area.level != 3:
                continue
            if not (area.const_home or area.const_priority or area.const_exec):
                continue
            assert area.device_type == "vfs"
            priority += 1
            assert priority <= 2
            params.extend(
                [
                    f"  PRI{priority}_USED TRUE",
                    f"  PRI{priority}_VOLUME {area.volume}",
                    f"  PRI{priority}_FLASH {area.flash}",
                    f"  PRI{priority}_PARTITION {area.partition}",
                    f"  PRI{priority}_FILENAME {area.filename}",
                ]
            )
        if flash_layout:
            params.append(f"  MODEL_FLASH_LAYOUT {flash_layout}")
        for memory in ['L1' ,'L2', 'L3', 'L2STATIC', 'L3STATIC']:
            params.append(f"  {memory}_MEMORY ${{CONFIG_MODEL_{memory}_MEMORY}}")
        params = "\n".join(params)
        return f"autotiler_add_model(\n{params})"


    def get_kconfig_menu(self, prefix="", codeblock=None):
        """ Get project kconfig menu for memory

        :meta private:
        """
        if not codeblock:
            codeblock = CodeBlock()
        sec_prompt = prefix.capitalize()
        codeblock.write(f'menu "{sec_prompt} Model Memory"')
        prefix = f"MODEL_{prefix}_"
        codeblock.indent()
        for level in range(2, 3 if self.has_l3_ram else 2):
            self.write_config_var(
                codeblock,
                f'{prefix}L{level+1}_MEMORY',
                'int',
                f'{sec_prompt} L{level+1} Memory',
                self.areas[level].size,
                [
                    f'Configure L{level+1} Memory available for the Autotiler for the {sec_prompt} model.',
                    f'It is set by default to {self.areas[level].size}'
                ]
            )

        flash_areas = [area for area in self.areas if area.is_flash]
        if len(flash_areas) == 2:
            self.write_config_var(
                codeblock,
                f'{prefix}L3_PRIFLASH_MEMORY',
                'int',
                f'{sec_prompt} L3 priveleged flash',
                flash_areas[0].size,
                [
                    f'Configure size of L3 priveleged flash space for the {sec_prompt} model.',
                    f'It is set by default to {flash_areas[0].size}'
                ]
            )

    def get_kconfig(self, prefix=""):
        """ Get project kconfig menu

        :meta private:
        """
        if prefix:
            prefix = f"CONFIG_MODEL_{prefix}_"
        else:
            prefix = "CONFIG_MODEL_"
        config = {}
        flash_areas = [area for area in self.areas if area.is_flash]
        if flash_areas:
            assert len(flash_areas) <= 2
            if len(flash_areas) > 1:
                config[f'{prefix}L3_PRIFLASH_MEMORY'] = flash_areas[0].size

            for idx, area in enumerate(flash_areas):
                config[f'{prefix}USE_{priority}'] = "TRUE"
                config[f'{prefix}{priority}_FILENAME'] = area.filename
                if area.device_type == "vfs":
                    priority = f'PRI{idx+1}'
                    config[f'{prefix}{priority}_VFS'] = "TRUE"
                    config[f'{prefix}{priority}_FLASH'] = area.flash
                    config[f'{prefix}{priority}_VOLUME'] = area.volume
                    config[f'{prefix}{priority}_PARTITION'] = area.partition
                else:
                    priority = f'PRI{idx+1}'
                    config[f'{prefix}{priority}_VFS'] = "FALSE"
                    config[f'{prefix}{priority}_READFS_FLASH'] = "mram" if area.device_type == "emram" else "flash"
        else:
            config[f'{prefix}HAS_NO_CONSTANTS'] = "TRUE"

        if self.areas[2].is_ram:
            l3_ram_area = self.areas[2]
            if l3_ram_area.device_type == "ospiram":
                config[f'{prefix}RAM_TYPE_OSPI'] = "TRUE"
            elif l3_ram_area.device_type == "hyperram":
                config[f'{prefix}RAM_TYPE_HYPER'] = "TRUE"
            elif l3_ram_area.device_type == "defaultram":
                config[f'{prefix}RAM_TYPE_DEFAULT'] = "TRUE"
            else:
                raise ValueError(f"unknown area {l3_ram_area.device_type}")

            config[f'{prefix}L3_MEMORY'] = self.areas[2].size
        config[f'{prefix}L2_MEMORY'] = self.areas[1].size
        config[f'{prefix}L1_MEMORY'] = self.areas[0].size

    L3_FLASH = ["AT_MEM_L3_DEFAULTFLASH",
                "AT_MEM_L3_OSPIFLASH", "AT_MEM_L3_HFLASH"]
    L3_RAM = ["AT_MEM_L3_DEFAULTRAM", "AT_MEM_L3_OSPIRAM", "AT_MEM_L3_HRAM"]

    @staticmethod
    def _get_loc(val, priv_flash, def_flash):
        if val == "AT_MEM_L2":
            return "l2"
        if val in MemoryConfiguration.L3_RAM:
            return "l3ram"
        if val == priv_flash:
            return "l3pri1"
        if val == def_flash or val in MemoryConfiguration.L3_FLASH:
            if priv_flash:
                return "l3pri2"
            return "l3pri1"
        raise ValueError(f"unable to map val {val} to memory area")

    @staticmethod
    def from_graph_and_opts(G: "NNGraph", opts: Mapping, use_ssbl=False) -> "MemoryConfiguration":
        """ Generate a memory configuration from a graph and model_settings

        Args:
            G (NNGraph): Graph to analyse
            opts (Mapping): AT options produced by model_settings
            use_ssbl (bool, optional): Use second stage bootloader. Defaults to False.

        Returns:
            MemoryConfiguration: Initialised memory configuration
        """
        if not opts['l1_size'] or not opts['l2_size']:
            raise ValueError("Need more than zero bytes of L1 and L2 memory")
        memory_configuration = MemoryConfiguration(
            areas=[
                MemoryArea.L1Memory("l1", opts['l1_size'], prefix=G.name),
                MemoryArea.L2Memory(
                    "l2",
                    opts['l2_size'],
                    externally_managed=opts['l2_ram_ext_managed'], prefix=G.name)
            ],
            use_ssbl=use_ssbl
        )
        if opts['l3_size']:
            memory_configuration.areas.append(
                MemoryArea.L3RAM(
                    'l3ram',
                    opts['l3_size'],
                    device_type='defaultram',
                    externally_managed=opts['l3_ram_ext_managed'], prefix=G.name)
            )
        priv_flash = opts.get('privileged_l3_flash_device')
        level = 1
        if priv_flash:
            filename = f"PRI{level}_L3_Flash_Const.dat"
            if (priv_flash in MemoryConfiguration.L3_FLASH):
                memory_configuration.areas.append(
                    MemoryArea.L3VFSFlash(
                        name=f"l3pri{level}",
                        size=opts.get('privileged_l3_flash_size'),
                        externally_managed=opts.get('privileged_l3_flash_ext_managed'),
                        partition=f"pri{level}_readfs",
                        filename=filename,
                        const_home=False, prefix=G.name),
                )
            elif priv_flash == "AT_MEM_L3_MRAMFLASH":
                memory_configuration.areas.append(
                    MemoryArea.L3VFSMRAM(
                        name=f"l3pri{level}",
                        size=opts.get('privileged_l3_flash_size'),
                        partition=f"pri{level}_readfs",
                        externally_managed=opts.get('privileged_l3_flash_ext_managed'),
                        filename=filename,
                        const_home=False, prefix=G.name)
                )
            else:
                raise ValueError(f"unknown priveleged flash area {priv_flash}")
            level += 1

        def_flash = opts.get('l3_flash_device')
        if def_flash:
            filename = f"PRI{level}_L3_Flash_Const.dat"
            if def_flash in MemoryConfiguration.L3_FLASH:
                memory_configuration.areas.append(
                    MemoryArea.L3VFSFlash(
                        name=f"l3pri{level}",
                        size=opts.get('l3_flash_mb', 64) * 1000000,
                        partition=f"pri{level}_readfs",
                        const_home=True,
                        filename=filename,
                        prefix=G.name,
                        externally_managed=opts.get('l3_flash_ext_managed'),
                        priority=level)
                )
            elif def_flash == "AT_MEM_L3_MRAMFLASH":
                memory_configuration.areas.append(
                    MemoryArea.L3VFSMRAM(
                        name=f"l3pri{level}",
                        size=opts.get('l3_flash_mb', 2) * 1000000,
                        partition=f"pri{level}_readfs",
                        const_home=True,
                        prefix=G.name,
                        externally_managed=opts.get('l3_flash_ext_managed'),
                        filename=filename,
                        priority=level)
                )
            else:
                raise ValueError(f"unknown default l3 flash area {def_flash}")
        for key in ['input', 'output', 'global']:
            for state in ['home', 'exec']:
                opt_key = f'default_{key}_{state}_location'
                val = opts.get(opt_key)
                if key == 'global':
                    # if graph_pref_l3_* is set this overrides default_global_*
                    mc_key = f'const_{state}'
                    opt_key = f'graph_pref_l3_{state}'
                    val = opts.get(opt_key, val)
                    # if graph_const_exec_from_flash is set then this overrides everything and
                    # forces home == exec
                    if state == 'exec' and opts.get('graph_const_exec_from_flash'):
                        opt_key = 'graph_pref_l3_home'
                        val = opts.get('graph_pref_l3_home', opts.get(
                            'default_global_home_location'))
                else:
                    mc_key = f'{key}_{state}'

                if not val:
                    raise ValueError(f"memory area for {key} variables in {state} state is not set")

                area_name = MemoryConfiguration._get_loc(
                    val, priv_flash, def_flash)
                mem_area = memory_configuration.get_area(area_name)
                if mem_area:
                    setattr(mem_area, mc_key, True)


        # now extract node options
        for node in G.nodes():
            if node.at_options.out_home_mem_loc:
                home_loc = MemoryConfiguration._get_loc(
                    node.at_options.out_home_mem_loc, priv_flash, def_flash)
            else:
                home_loc = None
            if node.at_options.out_exec_mem_loc:
                exec_loc = MemoryConfiguration._get_loc(
                    node.at_options.out_exec_mem_loc, priv_flash, def_flash)
            else:
                exec_loc = None
            if exec_loc or home_loc:
                memory_configuration.set_node(
                    node.name,
                    home=home_loc,
                    execute=exec_loc
                )

        return memory_configuration
