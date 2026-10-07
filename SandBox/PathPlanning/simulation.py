"""Éditeur de piste pygame et visualisation d'un chemin minimal."""

import importlib
import inspect
import os
from collections import deque
from tracemalloc import start
from matplotlib.pyplot import grid
import pygame
from pathplanning import find_path

CELL = 12
COLS, ROWS = 70, 48
GRID_X, GRID_Y = 20, 108
WIDTH, HEIGHT = 900, 760
TRACKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracks")
WHITE, BLACK = (255, 255, 255), (20, 20, 20)
BLUE, RED, GREEN = (45, 110, 220), (220, 55, 55), (30, 190, 85)
GRAY = (225, 225, 225)

def empty_grid():
	# 0 = piste praticable, 1 = bordure / obstacle.
	return [[0] * COLS for _ in range(ROWS)]

def local_shortest_path(grid, start, end):
	"""BFS de secours si pathplanning.py n'expose pas d'API reconnue."""
	if start is None or end is None:
		return None
	queue = deque([start])
	previous = {start: None}
	while queue:
		point = queue.popleft()
		if point == end:
			result = []
			while point is not None:
				result.append(point)
				point = previous[point]
			return result[::-1]
		x, y = point
		for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
			nx, ny = nxt
			if 0 <= nx < COLS and 0 <= ny < ROWS and grid[ny][nx] == 0 and nxt not in previous:
				previous[nxt] = point
				queue.append(nxt)
	return None

def project_path(grid, start):
	"""Essaie les fonctions usuelles du module pathplanning.py du projet."""
	result = find_path(grid, start)
	points = [(int(p[0]), int(p[1])) for p in result] if result is not None else None
	if points and all(0 <= x < COLS and 0 <= y < ROWS for x, y in points):
		return points

def save_track(grid, name):
	os.makedirs(TRACKS_DIR, exist_ok=True)
	if not name.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")):
		name += ".png"
	image = pygame.Surface((COLS, ROWS))
	for y, row in enumerate(grid):
		for x, cell in enumerate(row):
			image.set_at((x, y), BLACK if cell else WHITE)
	pygame.image.save(image, os.path.join(TRACKS_DIR, os.path.basename(name)))

def load_track(filename):
	image = pygame.transform.scale(pygame.image.load(filename), (COLS, ROWS))
	grid = empty_grid()
	for y in range(ROWS):
		for x in range(COLS):
			color = image.get_at((x, y))
			grid[y][x] = int((color.r + color.g + color.b) // 3 < 128)
	return grid

def main():
	pygame.init()
	screen = pygame.display.set_mode((WIDTH, HEIGHT))
	pygame.display.set_caption("Éditeur de piste — Path Planning")
	clock = pygame.time.Clock()
	font = pygame.font.SysFont(None, 22)
	grid, start, path = empty_grid(), None, None
	mode, status, entering_name = "wall", "Clic gauche : dessiner les bordures. Définissez Start, puis Path.", None
	actions = [("Mur", "wall"), ("Gomme", "erase"), ("Start", "start"), ("Path", "path"), ("Save", "save"), ("Load", "load"), ("Clear", "clear")]
	buttons = {}

	def cell_at(pos):
		x, y = (pos[0] - GRID_X) // CELL, (pos[1] - GRID_Y) // CELL
		return (x, y) if 0 <= x < COLS and 0 <= y < ROWS else None

	def edit_cell(cell):
		nonlocal start, path
		x, y = cell
		if mode == "wall":
			grid[y][x] = 1
		elif mode == "erase":
			grid[y][x] = 0
		elif mode == "start" and not grid[y][x]:
			start = cell
		path = None

	running = True
	while running:
		screen.fill((245, 245, 245))
		screen.blit(font.render("Piste : 0 = libre, 1 = bordure noire", True, BLACK), (20, 18))
		buttons.clear()
		for i, (label, action) in enumerate(actions):
			rect = pygame.Rect(20 + i * 105, 60, 98, 30)
			pygame.draw.rect(screen, BLUE if action == mode and action in ("wall", "erase", "start") else GRAY, rect)
			pygame.draw.rect(screen, BLACK, rect, 1)
			screen.blit(font.render(label, True, WHITE if action == mode else BLACK), (rect.x + 9, rect.y + 6))
			buttons[20 + i * 105] = (rect, action)

		for y, row in enumerate(grid):
			for x, value in enumerate(row):
				rect = pygame.Rect(GRID_X + x * CELL, GRID_Y + y * CELL, CELL, CELL)
				pygame.draw.rect(screen, BLACK if value else WHITE, rect)
				pygame.draw.rect(screen, (205, 205, 205), rect, 1)
		if path:
			for x, y in path:
				pygame.draw.rect(screen, GREEN, (GRID_X + x * CELL + 3, GRID_Y + y * CELL + 3, CELL - 6, CELL - 6))
		point, color = (start, BLUE)
		if point:
			x, y = point
			pygame.draw.rect(screen, color, (GRID_X + x * CELL + 1, GRID_Y + y * CELL + 1, CELL - 2, CELL - 2))

		info_y = GRID_Y + ROWS * CELL + 10
		screen.blit(font.render(status, True, BLACK), (20, info_y))
		files = sorted(f for f in os.listdir(TRACKS_DIR) if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg"))) if os.path.isdir(TRACKS_DIR) else []
		if entering_name is not None:
			screen.blit(font.render("Nom du fichier : " + entering_name + "_ (Entrée pour sauvegarder)", True, BLUE), (20, info_y + 25))
		elif files:
			screen.blit(font.render("Tracks (clic pour charger) :", True, BLACK), (20, info_y + 25))
			for i, filename in enumerate(files[:7]):
				rect = pygame.Rect(235 + i * 92, info_y + 22, 88, 24)
				pygame.draw.rect(screen, GRAY, rect)
				screen.blit(font.render(filename[:12], True, BLACK), (rect.x + 3, rect.y + 4))
		pygame.display.flip()

		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				running = False
			elif entering_name is not None and event.type == pygame.KEYDOWN:
				if event.key == pygame.K_RETURN:
					try:
						save_track(grid, entering_name or "track")
						status = "Piste sauvegardée dans tracks/."
					except (OSError, pygame.error) as error:
						status = "Erreur de sauvegarde : " + str(error)
					entering_name = None
				elif event.key == pygame.K_ESCAPE:
					entering_name = None
				elif event.key == pygame.K_BACKSPACE:
					entering_name = entering_name[:-1]
				elif event.unicode.isprintable() and event.unicode not in '\\/:*?"<>|':
					entering_name += event.unicode
			elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
				action = next((value for _, (rect, value) in buttons.items() if rect.collidepoint(event.pos)), None)
				if action in ("wall", "erase", "start"):
					mode = action
				elif action == "save":
					entering_name = "track"
				elif action == "load":
					status = "Cliquez sur une image de tracks/ pour la charger."
				elif action == "clear":
					grid, start, path = empty_grid(), None, None
					status = "Grille effacée."
				elif action == "path":
					binary_grid = [row[:] for row in grid]
					path = project_path(binary_grid, start)
					if path:
						status = "Chemin calculé par pathplanning.py."
					else:
						path = local_shortest_path(binary_grid, start, start)
						status = "Chemin calculé (BFS)." if path else "Aucun chemin : vérifiez Start et les bordures."
				else:
					cell = cell_at(event.pos)
					if cell:
						edit_cell(cell)
					else:
						for i, filename in enumerate(files[:7]):
							rect = pygame.Rect(235 + i * 92, info_y + 22, 88, 24)
							if rect.collidepoint(event.pos):
								try:
									grid = load_track(os.path.join(TRACKS_DIR, filename))
									start, path = None, None
									status = "Piste chargée : " + filename
								except (OSError, pygame.error) as error:
									status = "Erreur de chargement : " + str(error)
								break
			elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
				cell = cell_at(event.pos)
				if cell and not grid[cell[1]][cell[0]]:
					if start is None:
						start = cell
					path = None
			elif event.type == pygame.MOUSEMOTION and event.buttons[0] and mode in ("wall", "erase"):
				cell = cell_at(event.pos)
				if cell:
					edit_cell(cell)
		clock.tick(60)

	pygame.quit()

if __name__ == "__main__":
	main()