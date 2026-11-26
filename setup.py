from setuptools import setup, find_packages

def load_requires_from_file(filepath):
    with open(filepath) as fp:
        return [pkg_name.strip() for pkg_name in fp.readlines()]

setup(
    name='tmanual',
    version='2.0.0a1',
    description='tool to assist in measuring length development of structures',
    author='Nobuaki Mizumoto',
    author_email="nobuaki.mzmt@gmail.com",
    license='BSD-3',
    packages=find_packages(),
    python_requires='>=3.10',
    install_requires=[requirement for requirement in load_requires_from_file("requirements-v2.txt")
                      if requirement and not requirement.startswith('#')]
)
