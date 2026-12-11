let mouse_path = []
let click_times = []

document.addEventListener("mousemove", function(e){ 

mouse_path.push([e.clientX, e.clientY])

 }) 

document.addEventListener("click", function(){ 

click_times.push(Date.now()) 

}) 

function submitCaptcha(){ 

fetch("/submit",{ 

method:"POST", 
headers:{"Content-Type":"application/json"}, 

body: JSON.stringify({ 
mouse_path: mouse_path, 
click_times: click_times 
}) 

}) 

.then(res => res.json()) 

.then(data => { 

alert("Decision: " + data.decision) 

}) 

}
