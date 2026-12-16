from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='iet_cpu',
    version='0.1',
    ext_modules=[CppExtension(
        name='iet_cpu',
        sources=['binding.cpp', 'attention.cpp'],
        extra_compile_args=['-O3', '-g0', '-march=native', '-fopenmp', '-fno-math-errno'],
        extra_link_args=['-fopenmp'],
    )],
    cmdclass={'build_ext': BuildExtension},
)
