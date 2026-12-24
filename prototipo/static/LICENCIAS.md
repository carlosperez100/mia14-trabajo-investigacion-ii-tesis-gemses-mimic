# Licencias de las imágenes y las tipografías

Esta carpeta es pública: la aplicación la sirve en `app/static/`. No se guardan aquí historias clínicas, bases ni modelos.

- Imágenes (`img/*.webp`): proceden de Pixabay y se usan con su licencia de contenido. Esa licencia no permite venderlas ni distribuirlas sueltas, y precisa que recortarlas o cambiarles el color no cambia esa condición (https://pixabay.com/service/terms/, consultado el 23 de diciembre de 2026). Por ello no están en el repositorio: `.gitignore` las excluye y cada instalación las guarda en esta carpeta. Sin ellas, la aplicación muestra un panel con el emblema. El autor y el número de cada una están en `prototipo/diseno.py` (CREDITOS) y en la pestaña “Acerca del sistema”. Las imágenes son referenciales.
- Emblema (`img/emblema.svg`): es el del detector en GEM·VigIA.
- Tipografías (`fuentes/*.woff2`): EB Garamond e Inter, con la licencia SIL Open Font License 1.1. El texto de cada licencia está en `fuentes/OFL-eb-garamond.txt` y `fuentes/OFL-inter.txt`.
