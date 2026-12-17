-- The docs as pages of the site: the one pandoc filter (docs/web.md, "The docs").
-- It names the pages, points links between them at the built pages and every other
-- link into the repository at GitHub, links an instruction's name to its row of the
-- instruction table, drops HTML comments, and stops design.md where its old material begins.

-- The pages: name, title. The page <name> is built from design.md or docs/<name>.md
-- (either place) as <name>.html in _site/docs/. The template's page list names them
-- again, by hand. docs/web.md is not a page: the build skips it, and a link to it goes
-- to GitHub.
local pages = {
  { 'design',      'Design' },
  { 'qtx',         'QTX' },
  { 'machine',     'Machine' },
  { 'isa',         'ISA' },
  { 'instructions', 'Instructions' },
  { 'tensor-core', 'Tensor core' },
  { 'profile',     'Profile' },
}
local github = 'https://github.com/duck2/nanosm/blob/master/'
local readme = 'https://github.com/duck2/nanosm#readme'
local old_content = 'ignore below this!!! old content'

local title_of = {}
for _, p in ipairs(pages) do title_of[p[1]] = p[2] end

-- the page a path of the repository is, or nil
local function page_of(path)
  local name = path:match('^docs/([^/]+)%.md$') or (path == 'design.md' and 'design')
  if name and title_of[name] then return name end
end

-- The source, relative to the repository's root (pandoc runs there).
local source = (PANDOC_STATE.input_files[1] or ''):gsub('\\', '/'):gsub('^%./', '')
local this = page_of(source)
if not this then
  error('docs-filter.lua: ' .. source .. ' is not in the list of pages')
end
local source_dir = source:match('^(.*)/') or ''

-- a/b/../c -> a/c; nil when the path climbs out of the repository
local function normalize(path)
  local parts = {}
  for part in path:gmatch('[^/]+') do
    if part == '..' then
      if #parts == 0 then return nil end
      table.remove(parts)
    elseif part ~= '.' then
      table.insert(parts, part)
    end
  end
  return table.concat(parts, '/')
end

-- where a path of the repository (with its #anchor) goes on the site
local function address(full, anchor, trailing)
  local page = page_of(full)
  if page then return page .. '.html' .. anchor end
  if full == 'README.md' and anchor == '' then return readme end
  return github .. full .. (trailing or '') .. anchor
end

local function relink(target)
  if target == '' or target:match('^#') or target:match('^%a[%w+.-]*:') or target:match('^/') then
    return target
  end
  local path, anchor = target:match('^([^#]*)(.*)$')
  local full = normalize(source_dir == '' and path or source_dir .. '/' .. path)
  if not full then return target end
  return address(full, anchor, path:match('/$') and '/' or '')
end

-- `README.md`, `design.md`, `docs/qtx.md` written as code in the text: the page or the
-- README, as a link. The name is read from the repository's root, then from the source's
-- directory. Any other code is left alone.
local function link_code(code)
  if not code.text:match('^[%w._/-]+%.md$') then return nil end
  for _, path in ipairs({ code.text, source_dir .. '/' .. code.text }) do
    local full = normalize(path)
    if full and (page_of(full) or full == 'README.md') then
      return pandoc.Link({ code }, address(full, '')), false
    end
  end
end

-- The instructions' names: the anchors in the rows of docs/instructions.md's table, which
-- scripts/gen_isa_table.py writes. Code that is exactly one of them links to its row.
local instruction = {}
do
  local file = io.open('docs/instructions.md', 'r')
  if not file then error('docs-filter.lua: no docs/instructions.md (scripts/gen_isa_table.py writes it)') end
  for line in file:lines() do
    if line:match('^|') then
      for id in line:gmatch('<a id="([^"]+)"></a>') do instruction[id] = true end
    end
  end
  file:close()
end

local function link_instruction(code)
  if instruction[code.text] then
    return pandoc.Link({ code }, 'instructions.html#' .. code.text), false
  end
end

local function strip_comments(raw)
  if raw.format ~= 'html' then return nil end
  local text = raw.text:gsub('<!%-%-.-%-%->', '')
  if text:match('^%s*$') then return {} end
  if text ~= raw.text then
    raw.text = text
    return raw
  end
end

return {
  {
    -- design.md's old material: nothing from its heading on is kept
    Pandoc = function(doc)
      for i, block in ipairs(doc.blocks) do
        if block.t == 'Header' and pandoc.utils.stringify(block):lower() == old_content then
          local kept = {}
          for j = 1, i - 1 do kept[j] = doc.blocks[j] end
          doc.blocks = kept
          return doc
        end
      end
    end,
  },
  {
    RawBlock = strip_comments,
    RawInline = strip_comments,
  },
  {
    -- top down, so that code already inside a link is not linked again
    traverse = 'topdown',
    Link = function(link) link.target = relink(link.target); return link, false end,
    Code = link_code,
  },
  {
    -- an instruction's name as code, outside headings and links, on every page but the table's
    traverse = 'topdown',
    Header = function(header) return header, false end,
    Link = function(link) return link, false end,
    Code = this ~= 'instructions' and link_instruction or nil,
  },
  {
    -- the page's first heading of level 1 is its title, shown above the body and kept
    -- out of the contents; the page list's title names the browser's tab
    Pandoc = function(doc)
      for i, block in ipairs(doc.blocks) do
        if block.t == 'Header' then
          if block.level == 1 then
            doc.meta.heading = block.content
            doc.blocks:remove(i)
          end
          break
        end
      end
      doc.meta.pagetitle = title_of[this]
      doc.meta.pagefile = this .. '.html'
      doc.meta['here-' .. this] = true
      return doc
    end,
  },
}
