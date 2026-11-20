// glx_probe.c - which OpenGL implementation does a GLX client get? (used by scripts/autoware/probe_image.sh --x11)
// Build: gcc glx_probe.c -o glx_probe -lX11 -lGL      Run with DISPLAY set.
#include <GL/gl.h>
#include <GL/glx.h>
#include <X11/Xlib.h>
#include <stdio.h>

int main(void) {
  Display* d = XOpenDisplay(NULL);
  if (!d) { puts("XOpenDisplay failed (DISPLAY / X socket / xauth?)"); return 2; }
  int attr[] = {GLX_RGBA, GLX_DEPTH_SIZE, 24, GLX_DOUBLEBUFFER, None};
  XVisualInfo* vi = glXChooseVisual(d, DefaultScreen(d), attr);
  if (!vi) { puts("glXChooseVisual failed"); return 3; }
  GLXContext ctx = glXCreateContext(d, vi, NULL, True);
  if (!ctx) { puts("glXCreateContext failed"); return 4; }
  Window root = RootWindow(d, vi->screen);
  XSetWindowAttributes swa;
  swa.colormap = XCreateColormap(d, root, vi->visual, AllocNone);
  swa.border_pixel = 0;
  swa.event_mask = 0;
  Window w = XCreateWindow(d, root, 0, 0, 64, 64, 0, vi->depth, InputOutput, vi->visual, CWColormap | CWBorderPixel, &swa);
  if (!glXMakeCurrent(d, w, ctx)) { puts("glXMakeCurrent failed"); return 5; }
  printf("GLX client vendor: %s\n", glXGetClientString(d, GLX_VENDOR));
  printf("GLX server vendor: %s\n", glXQueryServerString(d, DefaultScreen(d), GLX_VENDOR));
  printf("direct rendering: %s\n", glXIsDirect(d, ctx) ? "Yes" : "No");
  printf("GL_VENDOR:   %s\n", (const char*)glGetString(GL_VENDOR));
  printf("GL_RENDERER: %s\n", (const char*)glGetString(GL_RENDERER));
  printf("GL_VERSION:  %s\n", (const char*)glGetString(GL_VERSION));
  glXMakeCurrent(d, None, NULL);
  glXDestroyContext(d, ctx);
  XCloseDisplay(d);
  return 0;
}
