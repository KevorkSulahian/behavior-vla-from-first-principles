-- Light/dark figure pairing (book layout v2).
-- For every figure whose image is ../figures/<name>.<ext> and which has a <name>-dark.<ext> twin, emit the figure
-- twice: once wrapped in .light-content and once (pointing at the twin) in .dark-content. Quarto hides the copy that
-- does not match the active theme (display: none, so assistive tech reads only one). Quarto keeps a single image
-- per figure, which is why the pairing happens at figure level, not image level.
-- Figures without a dark twin (the toy-experiment plots) get .light-only-figure: a light card in dark mode (CSS).
local function exists(path)
  local f = io.open(path, "r")
  if f then f:close() return true end
  return false
end

local function split(src)
  return src:match("^(.-figures/)([^/]+)%.(%a+)$")
end

local function twin_of(src)
  local dir, name, ext = split(src)
  if not name or name:match("%-dark$") then return nil end
  local rel = dir .. name .. "-dark." .. ext
  local base = pandoc.path.directory(quarto.doc.input_file)
  if exists(pandoc.path.normalize(pandoc.path.join({ base, rel }))) then return rel end
  return false
end

function Figure(fig)
  local src
  fig:walk({ Image = function(img) src = src or img.src end })
  if not src or not split(src) then return nil end
  local twin = twin_of(src)
  if twin == nil then return nil end
  if twin == false then
    return fig:walk({ Image = function(img) img.classes:insert("light-only-figure"); return img end })
  end
  local dark = fig:walk({ Image = function(img)
    if img.src == src then img.src = twin end
    return img
  end })
  return {
    pandoc.Div({ fig }, pandoc.Attr("", { "light-content" })),
    pandoc.Div({ dark }, pandoc.Attr("", { "dark-content" })),
  }
end
