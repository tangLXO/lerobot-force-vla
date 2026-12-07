"""Read Windows CPU-set metadata, without changing affinity or priority."""
import ctypes,json,struct
from pathlib import Path
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.GetSystemCpuSetInformation.argtypes=[ctypes.c_void_p,ctypes.c_ulong,ctypes.POINTER(ctypes.c_ulong),ctypes.c_void_p,ctypes.c_ulong]
size=ctypes.c_ulong();k.GetSystemCpuSetInformation(None,0,ctypes.byref(size),None,0)
buf=ctypes.create_string_buffer(size.value)
if not k.GetSystemCpuSetInformation(buf,size,ctypes.byref(size),None,0):raise ctypes.WinError(ctypes.get_last_error())
offset=0;rows=[]
while offset<size.value:
    length,kind=struct.unpack_from('<II',buf,offset)
    if kind==0:
        fields=struct.unpack_from('<IIIHBBBBBBIQ',buf,offset)
        rows.append(dict(zip(('size','type','id','group','logical_processor','core_index','last_level_cache','numa_node','efficiency_class','flags','scheduling_class','allocation_tag'),fields)))
    offset+=length
p=Path(__file__).resolve().parent/'cpu_topology.json';p.write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps([{'logical_processor':r['logical_processor'],'efficiency_class':r['efficiency_class'],'core_index':r['core_index']} for r in rows]))
