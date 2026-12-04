# Publicar en el repositorio de GitHub desde VS Code

El proyecto está preparado para versionarse: `.gitignore` conserva fuera las carpetas de entorno y caches, pero permite incluir el dataset de trabajo, los resultados y los dos modelos finales de la aplicación. No incluye checkpoints intermedios redundantes.

## Antes de comenzar

- Confirma que puedes iniciar sesión en GitHub desde VS Code.
- Abre la carpeta raíz `proyecto_arte_ia_corregido`, no una subcarpeta.
- El repositorio remoto indicado está vacío al momento de preparar estas instrucciones. Si otra persona lo inicializa antes, revisa primero su contenido antes de hacer `push`.

## Publicar el primer commit

En VS Code abre **Terminal → Nuevo terminal** y ejecuta desde la carpeta raíz:

```bash
git init -b main
git add .
git status --short
git commit -m "Añade proyecto de clasificación de pintura con IA"
git remote add origin https://github.com/idk0petrus/Proyecto-Final-Inteligencia-Artificial.git
git push -u origin main
```

`git status --short` permite revisar la lista antes de confirmar el commit. Asegúrate de que se incluyen los archivos `.keras` finales, `datos/metadata.csv`, las imágenes, los scripts, resultados, informe y presentación.

Al ejecutar `git push`, GitHub puede solicitar autenticación en el navegador o en el gestor de credenciales de VS Code. **No pegues contraseñas ni tokens en el código, archivos del proyecto o esta conversación.** Sigue el diálogo oficial de inicio de sesión.

## Si Git dice que `origin` ya existe

```bash
git remote set-url origin https://github.com/idk0petrus/Proyecto-Final-Inteligencia-Artificial.git
git push -u origin main
```

## Si el remoto ya no está vacío

No fuerces el `push`. Primero consulta su historial y contenido para evitar borrar trabajo de otra persona. Si hay cambios ajenos, integra el historial de manera explícita antes de publicar.

## Qué se excluye

`.gitignore` deja fuera entornos virtuales, archivos temporales, la caché de descarga y checkpoints intermedios `mejor_*.keras`. Conserva los checkpoints finales de la app, necesarios para predicción, y los archivos de métricas/configuración.
