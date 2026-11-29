-- Card 180: the yard. A flat fenced square with walls that hide parts of it, wool blocks the player can dig, carry
-- and place, and creatures that wander. Every server step the truth is logged (scoring only; never an input):
--   S step ready dtime x y z yaw pitch timeofday wielded | V name count ... | M id name x y z yaw | D itemstring x y z
--   B x y z name      a block of the layout, written once when the yard is built
--   N step dig|place x y z name
local S = minetest.settings
local N_MOB = tonumber(S:get("wm_n") or "4")
local MOB = S:get("wm_mob") or "mobs_mc:sheep"
local SEED = tonumber(S:get("wm_seed") or "1021")
local N_BLOCK = tonumber(S:get("wm_blocks") or "8")
local N_WALL = tonumber(S:get("wm_walls") or "2")
local C = {x = 120, y = 16, z = 92}          -- the yard's floor: x in [C.x - R, C.x + R], z in [C.z, C.z + 2R]
local R = 10
local WOOL = {"mcl_wool:red", "mcl_wool:blue", "mcl_wool:yellow", "mcl_wool:white"}
local rng = PcgRandom(SEED)
local f, ids, next_id, step, ready = nil, {}, 1, 0, false

local function log(line) if f then f:write(line .. "\n") end end

local function build(player)
  for x = C.x - R, C.x + R do
    for z = C.z, C.z + 2 * R do
      minetest.set_node({x = x, y = C.y, z = z}, {name = "mcl_core:dirt_with_grass"})
      for y = C.y + 1, C.y + 12 do minetest.set_node({x = x, y = y, z = z}, {name = "air"}) end
      if x == C.x - R or x == C.x + R or z == C.z or z == C.z + 2 * R then
        minetest.set_node({x = x, y = C.y + 1, z = z}, {name = "mcl_fences:fence"})
      end
    end
  end
  local used = {}
  local function free(x, z) return not used[x .. "," .. z] and (math.abs(x - C.x) > 1 or math.abs(z - (C.z + R)) > 1) end
  for _ = 1, N_WALL do                                    -- a wall: 5 long, 3 high, along x or along z
    local along_x = rng:next(0, 1) == 0
    local x0, z0 = C.x - R + 3 + rng:next(0, 2 * R - 10), C.z + 3 + rng:next(0, 2 * R - 10)
    for k = 0, 4 do
      local x, z = x0 + (along_x and k or 0), z0 + (along_x and 0 or k)
      if free(x, z) then
        used[x .. "," .. z] = true
        for y = C.y + 1, C.y + 3 do
          minetest.set_node({x = x, y = y, z = z}, {name = "mcl_core:stone"})
        end
        log(string.format("B %d %d %d mcl_core:stone", x, C.y + 1, z))
      end
    end
  end
  local placed = 0
  while placed < N_BLOCK do
    local x, z = C.x - R + 2 + rng:next(0, 2 * R - 4), C.z + 2 + rng:next(0, 2 * R - 4)
    if free(x, z) then
      used[x .. "," .. z] = true
      local name = WOOL[rng:next(1, #WOOL)]
      minetest.set_node({x = x, y = C.y + 1, z = z}, {name = name})
      log(string.format("B %d %d %d %s", x, C.y + 1, z, name))
      placed = placed + 1
    end
  end
  player:get_inventory():set_list("main", {})             -- empty hands: a block is dug by hand and carried
  player:set_pos({x = C.x, y = C.y + 0.5, z = C.z + R})
  player:set_look_horizontal(rng:next(0, 628) / 100)
  player:set_look_vertical(0.2)
  for _ = 1, N_MOB do
    local x, z = C.x - R + 2 + rng:next(0, 2 * R - 4), C.z + 2 + rng:next(0, 2 * R - 4)
    if free(x, z) then minetest.add_entity({x = x, y = C.y + 1, z = z}, MOB) end
  end
  ready = true
end

minetest.register_on_joinplayer(function(player)
  f = io.open(minetest.get_worldpath() .. "/wm_yard.log", "w")
  minetest.emerge_area({x = C.x - R - 2, y = C.y - 2, z = C.z - 2}, {x = C.x + R + 2, y = C.y + 14, z = C.z + 2 * R + 2},
    function(_, _, remaining) if remaining == 0 then build(player) end end)
end)

minetest.register_on_dignode(function(pos, oldnode)
  log(string.format("N %d dig %d %d %d %s", step, pos.x, pos.y, pos.z, oldnode.name))
end)
minetest.register_on_placenode(function(pos, newnode)
  log(string.format("N %d place %d %d %d %s", step, pos.x, pos.y, pos.z, newnode.name))
end)

minetest.register_globalstep(function(dtime)
  local player = minetest.get_connected_players()[1]
  if player == nil or f == nil then return end
  step = step + 1
  local pp = player:get_pos()
  local w = player:get_wielded_item():get_name()
  local parts = {string.format("S %d %d %.5f %.4f %.4f %.4f %.5f %.5f %.5f %s", step, ready and 1 or 0, dtime, pp.x, pp.y, pp.z,
                               player:get_look_horizontal(), player:get_look_vertical(), minetest.get_timeofday(),
                               w == "" and "-" or w)}
  local inv = {}
  for _, st in ipairs(player:get_inventory():get_list("main")) do
    if not st:is_empty() then inv[#inv + 1] = st:get_name() .. " " .. st:get_count() end
  end
  if #inv > 0 then parts[#parts + 1] = "V " .. table.concat(inv, " ") end
  for _, obj in ipairs(minetest.get_objects_inside_radius(pp, 40)) do
    local le = obj:get_luaentity()
    if le and le.name then
      local p = obj:get_pos()
      if string.find(le.name, "mobs_mc:") then
        if ids[le] == nil then ids[le] = next_id; next_id = next_id + 1 end
        parts[#parts + 1] = string.format("M %d %s %.4f %.4f %.4f %.4f", ids[le], le.name, p.x, p.y, p.z, obj:get_yaw() or 0)
      elseif le.name == "__builtin:item" then
        parts[#parts + 1] = string.format("D %s %.3f %.3f %.3f", (le.itemstring or "?"):gsub(" ", "_"), p.x, p.y, p.z)
      end
    end
  end
  f:write(table.concat(parts, " | ") .. "\n")
  f:flush()
end)

-- scoring only: when the player uses a wool block (place key), log what it pointed at and whether a node was placed
minetest.register_on_mods_loaded(function()
  for _, name in ipairs(WOOL) do
    local def = minetest.registered_nodes[name]
    local old_place = def and def.on_place or minetest.item_place
    minetest.override_item(name, {
      on_place = function(itemstack, placer, pointed_thing)
        local u, a = pointed_thing.under or {x = 0, y = 0, z = 0}, pointed_thing.above or {x = 0, y = 0, z = 0}
        log(string.format("U %d place %s under %d %d %d above %d %d %d", step, pointed_thing.type, u.x, u.y, u.z, a.x, a.y, a.z))
        return old_place(itemstack, placer, pointed_thing)
      end,
      on_secondary_use = function(itemstack, user, pointed_thing)
        log(string.format("U %d secondary %s", step, pointed_thing.type))
        return itemstack
      end,
    })
  end
end)
